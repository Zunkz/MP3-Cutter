// Hide the console window in release builds on Windows.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use eframe::egui;
use rand::Rng;
use rodio::buffer::SamplesBuffer;
use rodio::{OutputStream, OutputStreamHandle, Sink};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const DEFAULT_LEN_SECS: f32 = 20.0;
const DEFAULT_FADE_SECS: f32 = 0.75;
const MAX_CLIPS_PER_FILE: usize = 10;

// ───────────────────────────── audio core ─────────────────────────────

/// Fully decoded audio: interleaved f32 samples.
struct Audio {
    samples: Vec<f32>,
    channels: usize,
    sample_rate: u32,
}

impl Audio {
    fn frames(&self) -> usize {
        self.samples.len() / self.channels
    }
}

/// Where a clip lives inside a file (the audio itself is re-decoded on demand,
/// so many files can be queued without holding them all in memory).
#[derive(Clone, Copy)]
struct ClipSpec {
    start: usize, // in frames
    seg: usize,   // in frames
    total: usize, // total frames in the source file
    sample_rate: u32,
}

impl ClipSpec {
    fn start_secs(&self) -> f32 {
        self.start as f32 / self.sample_rate as f32
    }
    fn len_secs(&self) -> f32 {
        self.seg as f32 / self.sample_rate as f32
    }
}

/// A rendered (faded) clip, ready to play or encode.
struct Clip {
    samples: Vec<f32>,
    channels: usize,
    sample_rate: u32,
}

/// Decode an MP3. With `limit_frames`, stop as soon as that many frames are decoded
/// (a big saving when only an early part of the file is needed).
fn decode_mp3(path: &Path, limit_frames: Option<usize>) -> Result<Audio, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    hint.with_extension("mp3");

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported or corrupt file: {e}"))?;

    let mut format = probed.format;
    let (track_id, params) = {
        let track = format.default_track().ok_or("No audio track found")?;
        (track.id, track.codec_params.clone())
    };

    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .map_err(|e| format!("Cannot create decoder: {e}"))?;

    let mut sample_rate = params.sample_rate.unwrap_or(44_100);
    let mut channels = params.channels.map(|c| c.count()).unwrap_or(2);
    let mut samples: Vec<f32> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(_)) | Err(SymError::ResetRequired) => break,
            Err(e) => return Err(e.to_string()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                sample_rate = spec.rate;
                channels = spec.channels.count();
                let mut buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                buf.copy_interleaved_ref(decoded);
                samples.extend_from_slice(buf.samples());
                if let Some(l) = limit_frames {
                    if samples.len() / channels.max(1) >= l {
                        break;
                    }
                }
            }
            Err(SymError::DecodeError(_)) => continue, // skip bad frame
            Err(e) => return Err(e.to_string()),
        }
    }

    if samples.is_empty() || channels == 0 {
        return Err("No audio decoded".into());
    }
    Ok(Audio {
        samples,
        channels,
        sample_rate,
    })
}

/// Fast length check: total frames + sample rate WITHOUT decoding any audio
/// (reads the header, or just walks the packet headers). Used for cutting.
fn probe_frames(path: &Path) -> Result<(usize, u32), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    hint.with_extension("mp3");

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("Unsupported or corrupt file: {e}"))?;

    let mut format = probed.format;
    let (track_id, params) = {
        let track = format.default_track().ok_or("No audio track found")?;
        (track.id, track.codec_params.clone())
    };
    let sample_rate = params.sample_rate.unwrap_or(44_100);

    if let Some(n) = params.n_frames {
        if n > 0 {
            return Ok((n as usize, sample_rate));
        }
    }

    let mut total: u64 = 0;
    loop {
        match format.next_packet() {
            Ok(p) => {
                if p.track_id() == track_id {
                    total += p.dur;
                }
            }
            Err(SymError::IoError(_)) | Err(SymError::ResetRequired) => break,
            Err(e) => return Err(e.to_string()),
        }
    }
    if total == 0 {
        return Err("No audio found".into());
    }
    Ok((total as usize, sample_rate))
}

/// Pick `n` random segments of `len_secs` (avoiding overlap where possible).
fn make_specs(total: usize, sample_rate: u32, len_secs: f32, n: usize) -> Vec<ClipSpec> {
    let total = total.max(1);
    let seg = ((len_secs * sample_rate as f32) as usize).clamp(1, total);
    let max_start = total - seg;
    let mut rng = rand::thread_rng();

    let mut starts: Vec<usize> = Vec::new();
    for _ in 0..n {
        let mut pick = None;
        for _ in 0..500 {
            let s = if max_start > 0 {
                rng.gen_range(0..=max_start)
            } else {
                0
            };
            if starts.iter().all(|&o| s + seg <= o || o + seg <= s) {
                pick = Some(s);
                break;
            }
        }
        let s = match pick {
            Some(s) => s,
            None => {
                if max_start > 0 {
                    rng.gen_range(0..=max_start)
                } else {
                    0
                }
            }
        };
        starts.push(s);
    }
    starts.sort_unstable();

    starts
        .into_iter()
        .map(|start| ClipSpec {
            start,
            seg,
            total,
            sample_rate,
        })
        .collect()
}

/// Render a clip from decoded audio with linear fade in/out.
/// Target loudness for "Normalize volume" (RMS, dBFS) and the peak ceiling (dBFS).
const NORMALIZE_RMS_DB: f32 = -16.0;
const NORMALIZE_PEAK_DB: f32 = -1.0;

/// Scale `samples` so their RMS level hits the target, without letting the peak clip.
fn normalize_samples(samples: &mut [f32]) {
    if samples.is_empty() {
        return;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    let peak = samples.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
    if rms < 1e-5 || peak < 1e-5 {
        return; // silence
    }
    let want = 10f32.powf(NORMALIZE_RMS_DB / 20.0) / rms;
    let ceiling = 10f32.powf(NORMALIZE_PEAK_DB / 20.0) / peak;
    let gain = want.min(ceiling);
    for s in samples.iter_mut() {
        *s *= gain;
    }
}

fn build_clip(audio: &Audio, spec: ClipSpec, fade_secs: f32, normalize: bool) -> Clip {
    let ch = audio.channels;
    let total = audio.frames();
    let seg = spec.seg.min(total).max(1);
    let start = spec.start.min(total - seg);
    let mut samples = audio.samples[start * ch..(start + seg) * ch].to_vec();
    if normalize {
        normalize_samples(&mut samples);
    }

    let fade = ((fade_secs * audio.sample_rate as f32) as usize).min(seg / 2);
    if fade > 0 {
        for i in 0..seg {
            let mut gain = 1.0f32;
            if i < fade {
                gain = i as f32 / fade as f32;
            }
            if i >= seg - fade {
                gain = gain.min((seg - i) as f32 / fade as f32);
            }
            for c in 0..ch {
                samples[i * ch + c] *= gain;
            }
        }
    }

    Clip {
        samples,
        channels: ch,
        sample_rate: audio.sample_rate,
    }
}

fn save_wav(path: &Path, clip: &Clip) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: clip.channels as u16,
        sample_rate: clip.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
    for &s in &clip.samples {
        let v = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        w.write_sample(v).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

fn save_mp3(path: &Path, clip: &Clip) -> Result<(), String> {
    use mp3lame_encoder::{Bitrate, Builder, FlushNoGap, InterleavedPcm, MonoPcm, Quality};

    let ch = clip.channels;
    let to_i16 = |s: f32| (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;

    // LAME handles mono or stereo only; for >2 channels keep the first two.
    let out_channels: u8 = if ch == 1 { 1 } else { 2 };
    let pcm: Vec<i16> = if ch <= 2 {
        clip.samples.iter().map(|&s| to_i16(s)).collect()
    } else {
        clip.samples
            .chunks(ch)
            .flat_map(|f| [to_i16(f[0]), to_i16(f[1])])
            .collect()
    };

    let mut b = Builder::new().ok_or("Could not create MP3 encoder")?;
    b.set_num_channels(out_channels)
        .map_err(|e| format!("{e:?}"))?;
    b.set_sample_rate(clip.sample_rate)
        .map_err(|e| format!("{e:?}"))?;
    b.set_brate(Bitrate::Kbps192).map_err(|e| format!("{e:?}"))?;
    b.set_quality(Quality::Good).map_err(|e| format!("{e:?}"))?;
    let mut enc = b.build().map_err(|e| format!("{e:?}"))?;

    let mut out: Vec<u8> = Vec::new();
    out.reserve(mp3lame_encoder::max_required_buffer_size(pcm.len()));

    let written = if out_channels == 1 {
        enc.encode(MonoPcm(&pcm), out.spare_capacity_mut())
    } else {
        enc.encode(InterleavedPcm(&pcm), out.spare_capacity_mut())
    }
    .map_err(|e| format!("{e:?}"))?;
    unsafe { out.set_len(out.len().wrapping_add(written)) };

    let flushed = enc
        .flush::<FlushNoGap>(out.spare_capacity_mut())
        .map_err(|e| format!("{e:?}"))?;
    unsafe { out.set_len(out.len().wrapping_add(flushed)) };

    std::fs::write(path, out).map_err(|e| e.to_string())
}

/// Output formats. MP3 and WAV are built in; the rest are encoded by ffmpeg.
#[derive(Clone, Copy, PartialEq)]
enum Format {
    Mp3,
    Wav,
    Flac,
    Ogg,
    M4a,
    Opus,
    Aiff,
}

impl Format {
    const ALL: [Format; 7] = [
        Format::Mp3,
        Format::Wav,
        Format::Flac,
        Format::Ogg,
        Format::M4a,
        Format::Opus,
        Format::Aiff,
    ];

    fn ext(self) -> &'static str {
        match self {
            Format::Mp3 => "mp3",
            Format::Wav => "wav",
            Format::Flac => "flac",
            Format::Ogg => "ogg",
            Format::M4a => "m4a",
            Format::Opus => "opus",
            Format::Aiff => "aiff",
        }
    }

    fn label(self) -> &'static str {
        match self {
            Format::Mp3 => "MP3",
            Format::Wav => "WAV",
            Format::Flac => "FLAC (needs ffmpeg)",
            Format::Ogg => "OGG Vorbis (needs ffmpeg)",
            Format::M4a => "M4A / AAC (needs ffmpeg)",
            Format::Opus => "Opus (needs ffmpeg)",
            Format::Aiff => "AIFF (needs ffmpeg)",
        }
    }

    fn ffmpeg_args(self) -> &'static [&'static str] {
        match self {
            Format::Flac => &["-c:a", "flac"],
            Format::Ogg => &["-c:a", "libvorbis", "-q:a", "5"],
            Format::M4a => &["-c:a", "aac", "-b:a", "192k"],
            Format::Opus => &["-c:a", "libopus", "-b:a", "128k"],
            Format::Aiff => &["-c:a", "pcm_s16be"],
            _ => &[],
        }
    }
}

static TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

/// Use ffmpeg(.exe) sitting next to this program if present, otherwise the one on PATH.
fn ffmpeg_path() -> PathBuf {
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let local = dir.join(name);
            if local.is_file() {
                return local;
            }
        }
    }
    PathBuf::from(name)
}

/// Use yt-dlp(.exe) sitting next to this program if present, otherwise the one on PATH.
fn ytdlp_path() -> PathBuf {
    let name = if cfg!(windows) { "yt-dlp.exe" } else { "yt-dlp" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let local = dir.join(name);
            if local.is_file() {
                return local;
            }
        }
    }
    PathBuf::from(name)
}

/// A yt-dlp command with piped output, UTF-8 forced and no console window on Windows.
fn ytdlp_command() -> std::process::Command {
    let mut cmd = std::process::Command::new(ytdlp_path());
    cmd.env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn ytdlp_spawn_err(e: std::io::Error) -> String {
    if e.kind() == std::io::ErrorKind::NotFound {
        "yt-dlp not found. Install it (e.g. `winget install yt-dlp`) and make sure it is on PATH, or put yt-dlp.exe next to this program. ffmpeg is needed too".into()
    } else {
        format!("yt-dlp: {e}")
    }
}

fn first_ytdlp_error(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|l| l.starts_with("ERROR"))
        .map(String::from)
}

/// One entry of a remote playlist.
#[derive(Clone)]
struct RemoteTrack {
    id: String,
    title: String,
    duration: String,
    selected: bool,
}

/// List a video / playlist / album without downloading anything.
fn fetch_playlist(url: &str) -> Result<(String, Vec<RemoteTrack>), String> {
    let out = ytdlp_command()
        .args([
            "--flat-playlist",
            "--yes-playlist",
            "--ignore-errors",
            "--no-warnings",
            "--print",
            "%(id)s\t%(title)s\t%(duration_string)s\t%(playlist_title)s",
            "--",
        ])
        .arg(url)
        .output()
        .map_err(ytdlp_spawn_err)?;

    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let field = |s: Option<&str>| -> String {
        let s = s.unwrap_or("").trim();
        if s == "NA" {
            String::new()
        } else {
            s.to_string()
        }
    };
    let mut tracks = Vec::new();
    let mut list_title = String::new();
    for line in text.lines() {
        let mut f = line.split('\t');
        let id = field(f.next());
        if id.is_empty() {
            continue;
        }
        let title = field(f.next());
        let duration = field(f.next());
        let pl = field(f.next());
        if list_title.is_empty() {
            list_title = pl;
        }
        tracks.push(RemoteTrack {
            title: if title.is_empty() { id.clone() } else { title },
            id,
            duration,
            selected: true,
        });
    }
    if tracks.is_empty() {
        let err = String::from_utf8_lossy(&out.stderr).to_string();
        return Err(first_ytdlp_error(&err).unwrap_or_else(|| "No tracks found at that link".into()));
    }
    Ok((list_title, tracks))
}

/// Download one video as MP3. `Ok(None)` means it was stopped.
fn download_one(id: &str, dir: &Path, stop: &AtomicBool) -> Result<Option<PathBuf>, String> {
    let mut cmd = ytdlp_command();
    cmd.args([
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "2",
        "--embed-metadata",
        "--embed-thumbnail",
        "--convert-thumbnails",
        "jpg",
        "--no-warnings",
        "--windows-filenames",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "--concurrent-fragments",
        "4",
        "--http-chunk-size",
        "10M",
        "--no-mtime",
        "--no-simulate",
        "--print",
        "after_move:filepath",
        "-o",
        "%(title).150B [%(id)s].%(ext)s",
    ])
    .arg("-P")
    .arg(dir);
    let ff = ffmpeg_path();
    if ff.is_file() {
        cmd.arg("--ffmpeg-location").arg(&ff);
    }
    cmd.arg("--")
        .arg(format!("https://www.youtube.com/watch?v={id}"));

    let mut child = cmd.spawn().map_err(ytdlp_spawn_err)?;
    let so = child.stdout.take();
    let se = child.stderr.take();
    let h_out = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = so {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let h_err = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = se {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    loop {
        if stop.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            return Ok(None);
        }
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => thread::sleep(Duration::from_millis(100)),
            Err(e) => return Err(e.to_string()),
        }
    }
    let out = String::from_utf8_lossy(&h_out.join().unwrap_or_default()).to_string();
    let err = String::from_utf8_lossy(&h_err.join().unwrap_or_default()).to_string();
    let file = out
        .lines()
        .map(str::trim)
        .rev()
        .find(|l| !l.is_empty() && Path::new(l).is_file());
    match file {
        Some(f) => Ok(Some(PathBuf::from(f))),
        None => Err(first_ytdlp_error(&err).unwrap_or_else(|| "download failed".into())),
    }
}

/// Encode via ffmpeg: write a temporary WAV, convert it, delete the WAV.
fn save_ffmpeg(path: &Path, clip: &Clip, format: Format) -> Result<(), String> {
    let tmp = std::env::temp_dir().join(format!(
        "mp3clipper_{}_{}.wav",
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    save_wav(&tmp, clip)?;

    let mut cmd = std::process::Command::new(ffmpeg_path());
    cmd.args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&tmp)
        .args(format.ffmpeg_args())
        .arg(path);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let result = cmd.output();
    let _ = std::fs::remove_file(&tmp);

    match result {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => Err(format!(
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&o.stderr).trim()
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Err(
            "ffmpeg not found. Install ffmpeg and add it to PATH (or put ffmpeg.exe next to this program) to export this format"
                .into(),
        ),
        Err(e) => Err(format!("ffmpeg: {e}")),
    }
}

fn write_clip(path: &Path, clip: &Clip, format: Format) -> Result<(), String> {
    match format {
        Format::Mp3 => save_mp3(path, clip),
        Format::Wav => save_wav(path, clip),
        other => save_ffmpeg(path, clip, other),
    }
}

/// Album art from the file's ID3 tag, shrunk and blurred, as (width, height, RGBA bytes).
fn load_cover(path: &Path) -> Option<(usize, usize, Vec<u8>)> {
    let tag = id3::Tag::read_from_path(path).ok()?;
    let pic = tag
        .pictures()
        .find(|p| p.picture_type == id3::frame::PictureType::CoverFront)
        .or_else(|| tag.pictures().next())?;
    let img = image::load_from_memory(&pic.data).ok()?;
    let small = img.thumbnail(64, 64).to_rgba8();
    let blurred = image::imageops::blur(&small, 3.0);
    Some((
        blurred.width() as usize,
        blurred.height() as usize,
        blurred.into_raw(),
    ))
}

fn fmt_time(secs: f32) -> String {
    let m = (secs / 60.0) as u32;
    let s = secs - m as f32 * 60.0;
    format!("{m}:{s:05.2}")
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string()
}

fn is_mp3(path: &Path) -> bool {
    path.extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("mp3"))
        .unwrap_or(false)
}

/// Build a unique output path inside `dir` (case-insensitive, within this export).
fn unique_path(dir: &Path, base: &str, ext: &str, used: &mut HashSet<String>) -> PathBuf {
    let mut name = format!("{base}.{ext}");
    let mut k = 2;
    while !used.insert(name.to_lowercase()) {
        name = format!("{base}_{k}.{ext}");
        k += 1;
    }
    dir.join(name)
}

/// (file name, title, artist) as listed in the radio's playlist.json
type PlaylistItem = (String, String, Option<String>);

fn sanitize_filename(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_control() || "<>:\"/\\|?*".contains(c) {
                ' '
            } else {
                c
            }
        })
        .collect();
    let joined = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    joined.trim_matches(|c: char| c == '.' || c == ' ').to_string()
}

/// Drop a trailing bitrate tag such as "128k", "(192kbps)" (the radio player does the same).
fn strip_bitrate(s: &str) -> String {
    let sep = |c: char| c.is_whitespace() || c == '_' || c == '-';
    let mut t = s.trim_end();
    if t.ends_with(')') || t.ends_with(']') {
        t = &t[..t.len() - 1];
    }
    let lower = t.to_ascii_lowercase();
    let t2 = if lower.ends_with("kbps") {
        &t[..t.len() - 4]
    } else if lower.ends_with('k') {
        &t[..t.len() - 1]
    } else {
        return s.to_string();
    };
    let t2 = t2.trim_end();
    let digits = t2.chars().rev().take_while(|c| c.is_ascii_digit()).count();
    if !(2..=3).contains(&digits) {
        return s.to_string();
    }
    let rest = &t2[..t2.len() - digits];
    rest.trim_end_matches(|c: char| sep(c) || c == '(' || c == '[')
        .to_string()
}

/// Split "Artist - Title" / "Artist by Title"-style names (same rule as the radio player).
fn parse_filename_meta(stem: &str) -> (String, Option<String>) {
    let name = strip_bitrate(&stem.replace('_', " "));
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = name.to_ascii_lowercase();
    let mut best: Option<(usize, usize)> = None; // (index, separator length)
    for sep in [" - ", " – ", " — ", " by "] {
        if let Some(i) = lower.find(sep) {
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, sep.len()));
            }
        }
    }
    match best {
        Some((i, l)) if i > 0 && i + l < name.len() => (
            name[i + l..].trim().to_string(),
            Some(name[..i].trim().to_string()),
        ),
        _ => (name, None),
    }
}

/// Title/artist from the source's ID3 tags, falling back to its filename.
fn read_meta(path: &Path) -> (String, Option<String>) {
    use id3::TagLike;
    let tag = id3::Tag::read_from_path(path).ok();
    let clean = |s: &str| {
        let v = s.replace('\0', ", ").trim().to_string();
        if v.is_empty() {
            None
        } else {
            Some(v)
        }
    };
    let tag_title = tag.as_ref().and_then(|t| t.title()).and_then(clean);
    let tag_artist = tag
        .as_ref()
        .and_then(|t| t.artist().or_else(|| t.album_artist()))
        .and_then(clean);

    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "clip".into());
    let (file_title, file_artist) = parse_filename_meta(&stem);

    match (tag_title, tag_artist) {
        (Some(t), Some(a)) => (t, Some(a)),
        // Downloaded tracks often carry "Artist - Title" as the whole title tag.
        (Some(t), None) => {
            let (pt, pa) = parse_filename_meta(&t);
            (pt, pa.or(file_artist))
        }
        (None, a) => (file_title, a.or(file_artist)),
    }
}

const AUDIO_EXTS: [&str; 6] = ["mp3", "ogg", "m4a", "wav", "opus", "aac"];

/// Rebuild `playlist.json` so it matches the audio files actually in `dir`:
/// - clips from this export get their fresh title/artist,
/// - files already listed keep their existing entry,
/// - other audio files in the folder are added (tags read from the file),
/// - entries whose file no longer exists are dropped.
fn update_playlist(dir: &Path, items: &[PlaylistItem]) -> Result<usize, String> {
    use serde_json::{json, Value};
    let path = dir.join("playlist.json");

    // Existing entries by file name (an unreadable/invalid file is simply rebuilt).
    let mut existing: HashMap<String, Value> = HashMap::new();
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Ok(Value::Array(a)) = serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')) {
            for v in a {
                let file = match &v {
                    Value::String(s) => Some(s.clone()),
                    Value::Object(o) => o.get("file").and_then(|f| f.as_str()).map(String::from),
                    _ => None,
                };
                if let Some(f) = file {
                    existing.insert(f, v);
                }
            }
        }
    }

    let fresh: HashMap<&str, &PlaylistItem> = items.iter().map(|i| (i.0.as_str(), i)).collect();

    let mut files: Vec<String> = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read folder: {e}"))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .filter(|e| {
            e.path()
                .extension()
                .map(|x| {
                    let x = x.to_string_lossy().to_ascii_lowercase();
                    AUDIO_EXTS.contains(&x.as_str())
                })
                .unwrap_or(false)
        })
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    files.sort_by_key(|f| f.to_lowercase());

    let make = |file: &str, title: &str, artist: &Option<String>| {
        let mut o = json!({ "file": file, "title": title });
        if let Some(a) = artist {
            o["artist"] = json!(a);
        }
        o
    };

    let mut list: Vec<Value> = Vec::new();
    for f in files {
        let entry = if let Some((_, t, a)) = fresh.get(f.as_str()) {
            make(&f, t, a)
        } else if let Some(v) = existing.get(&f) {
            v.clone()
        } else {
            let (t, a) = read_meta(&dir.join(&f));
            make(&f, &t, &a)
        };
        list.push(entry);
    }

    let text = serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("playlist.json: {e}"))?;
    Ok(list.len())
}

/// Decode one source file and write all of its clips to `dir`.
/// In `site` mode: MP3 only, "Title.mp3" names, ID3 tags (title + artist), returns playlist entries.
fn export_entry(
    path: &Path,
    specs: &[ClipSpec],
    fade: f32,
    normalize: bool,
    dir: &Path,
    format: Format,
    site: bool,
    used: &Mutex<HashSet<String>>,
) -> Result<(Vec<PlaylistItem>, Option<String>), String> {
    // Only decode as far as the last clip needs.
    let limit = specs.iter().map(|sp| sp.start + sp.seg).max();
    let audio = decode_mp3(path, limit)?;
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "clip".into());
    let ext = format.ext();
    let (title, artist) = if site {
        read_meta(path)
    } else {
        (String::new(), None)
    };

    let mut items = Vec::new();
    let mut warn: Option<String> = None;
    for (k, spec) in specs.iter().enumerate() {
        let clip = build_clip(&audio, *spec, fade, normalize);
        let base = if site {
            // File name is just the song title; the artist lives in the ID3 tag
            // and playlist.json.
            let b = sanitize_filename(&title);
            if b.is_empty() {
                "clip".to_string()
            } else {
                b
            }
        } else if specs.len() == 1 {
            format!("{stem}_clip")
        } else {
            format!("{stem}_clip{:02}", k + 1)
        };
        let out = {
            let mut guard = used.lock().unwrap();
            unique_path(dir, &base, ext, &mut guard)
        };
        write_clip(&out, &clip, format)?;

        if site {
            use id3::TagLike;
            let mut tag = id3::Tag::new();
            tag.set_title(title.clone());
            if let Some(a) = &artist {
                tag.set_artist(a.clone());
            }
            if let Err(e) = tag.write_to_path(&out, id3::Version::Id3v24) {
                warn.get_or_insert(format!("ID3 tag not written: {e}"));
            }
            let file = out
                .file_name()
                .map(|f| f.to_string_lossy().to_string())
                .unwrap_or_default();
            items.push((file, title.clone(), artist.clone()));
        }
    }
    Ok((items, warn))
}

// ───────────────────────────── GUI state ─────────────────────────────

struct Entry {
    path: PathBuf,
    clips: Vec<ClipSpec>,
    error: Option<String>,
    cover: Option<egui::TextureHandle>,
}

enum Msg {
    Cut {
        idx: usize,
        result: Result<Vec<ClipSpec>, String>,
    },
    Exported {
        name: String,
        err: Option<String>,
    },
    PlaylistOk(usize),
    PlaylistErr(String),
    TrackStart(String),
    TrackDone {
        path: Option<PathBuf>,
        err: Option<String>,
    },
    Finished,
}

#[derive(Clone, Copy, PartialEq)]
enum JobKind {
    Cut,
    Export,
    Download,
}

struct Busy {
    kind: JobKind,
    done: usize,
    total: usize,
}

enum Action {
    Play(usize, usize),
    Stop,
    Remove(usize),
    Reroll(usize, usize),
}

enum PlayerAction {
    Toggle,
    Seek(f32),
    Stop,
}

/// A loaded preview clip with a seekable position.
struct Player {
    _stream: OutputStream, // must stay alive for audio to play
    handle: OutputStreamHandle,
    sink: Sink,
    samples: Vec<f32>,
    channels: usize,
    sample_rate: u32,
    entry: (usize, usize),
    label: String,
    len: f32,        // clip length in seconds
    offset: f32,     // position (s) when playback last (re)started
    started: Instant, // when playback last (re)started
    paused: bool,
    paused_pos: f32,
}

impl Player {
    fn position(&self) -> f32 {
        if self.paused {
            self.paused_pos
        } else {
            (self.offset + self.started.elapsed().as_secs_f32()).min(self.len)
        }
    }

    fn finished(&self) -> bool {
        !self.paused && self.sink.empty()
    }

    /// (Re)start playback from `t` seconds, keeping the paused/playing state.
    fn start_from(&mut self, t: f32) -> Result<(), String> {
        let t = t.clamp(0.0, self.len);
        let frames = self.samples.len() / self.channels;
        let frame = ((t * self.sample_rate as f32) as usize).min(frames);
        self.sink.stop();
        let sink = Sink::try_new(&self.handle).map_err(|e| e.to_string())?;
        if self.paused {
            sink.pause();
        }
        sink.append(SamplesBuffer::new(
            self.channels as u16,
            self.sample_rate,
            self.samples[frame * self.channels..].to_vec(),
        ));
        self.sink = sink;
        self.offset = t;
        self.started = Instant::now();
        self.paused_pos = t;
        Ok(())
    }

    fn toggle_pause(&mut self) {
        if self.finished() {
            let _ = self.start_from(0.0); // replay from the start
            return;
        }
        if self.paused {
            self.paused = false;
            self.sink.play();
            self.offset = self.paused_pos;
            self.started = Instant::now();
        } else {
            self.paused_pos = self.position();
            self.paused = true;
            self.sink.pause();
        }
    }
}

/// State of the YouTube downloader popup.
#[derive(Default)]
struct DlPopup {
    open: bool,
    url: String,
    fetching: bool,
    fetch_rx: Option<Receiver<Result<(String, Vec<RemoteTrack>), String>>>,
    playlist_title: String,
    tracks: Vec<RemoteTrack>,
    from: usize,
    to: usize,
    error: Option<String>,
    current: String,
    workers: usize,
}

struct App {
    entries: Vec<Entry>,
    seg_len: f32,
    fade: f32,
    normalize: bool,
    clips_per_file: usize,
    out_format: Format,
    site_format: bool,
    export_site: bool,
    dl: DlPopup,
    dl_stop: Arc<AtomicBool>,
    pending_auto_cut: bool,
    ok_count: usize,
    playlist_count: Option<usize>,
    status: String,
    busy: Option<Busy>,
    rx: Option<Receiver<Msg>>,
    job_errors: Vec<String>,
    export_dir: Option<PathBuf>,
    player: Option<Player>,
    seek_drag: Option<f32>,
    cover_tx: Sender<(PathBuf, (usize, usize, Vec<u8>))>,
    cover_rx: Receiver<(PathBuf, (usize, usize, Vec<u8>))>,
    pending_covers: Vec<PathBuf>,
}

impl Default for App {
    fn default() -> Self {
        let (cover_tx, cover_rx) = mpsc::channel();
        Self {
            cover_tx,
            cover_rx,
            pending_covers: Vec::new(),
            entries: Vec::new(),
            seg_len: DEFAULT_LEN_SECS,
            fade: DEFAULT_FADE_SECS,
            normalize: false,
            clips_per_file: 1,
            out_format: Format::Mp3,
            site_format: true,
            export_site: false,
            dl: DlPopup {
                workers: 4,
                ..DlPopup::default()
            },
            dl_stop: Arc::new(AtomicBool::new(false)),
            pending_auto_cut: false,
            ok_count: 0,
            playlist_count: None,
            status: "Add one or more MP3 files (or drag them onto the window).".into(),
            busy: None,
            rx: None,
            job_errors: Vec::new(),
            export_dir: None,
            player: None,
            seek_drag: None,
        }
    }
}

impl App {
    fn add_paths(&mut self, paths: Vec<PathBuf>) {
        let mut added = 0;
        for p in paths {
            if !is_mp3(&p) || self.entries.iter().any(|e| e.path == p) {
                continue;
            }
            self.pending_covers.push(p.clone());
            self.entries.push(Entry {
                path: p,
                clips: Vec::new(),
                error: None,
                cover: None,
            });
            added += 1;
        }
        if added > 0 {
            self.status = format!(
                "Added {added} file(s). {} in the list. Click “Cut random segments”.",
                self.entries.len()
            );
        }
    }

    /// Load album covers for newly added files on a background thread.
    fn spawn_cover_loader(&mut self, ctx: &egui::Context) {
        let paths = std::mem::take(&mut self.pending_covers);
        if paths.is_empty() {
            return;
        }
        let tx = self.cover_tx.clone();
        let ctx = ctx.clone();
        thread::spawn(move || {
            for p in paths {
                if let Some(data) = load_cover(&p) {
                    let _ = tx.send((p, data));
                    ctx.request_repaint();
                }
            }
        });
    }

    /// Turn finished covers into GPU textures.
    fn poll_covers(&mut self, ctx: &egui::Context) {
        while let Ok((path, (w, h, rgba))) = self.cover_rx.try_recv() {
            if let Some(entry) = self.entries.iter_mut().find(|e| e.path == path) {
                let img = egui::ColorImage::from_rgba_unmultiplied([w, h], &rgba);
                entry.cover = Some(ctx.load_texture(
                    format!("cover:{}", path.display()),
                    img,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
    }

    fn pick_files(&mut self) {
        if let Some(paths) = rfd::FileDialog::new()
            .add_filter("MP3 audio", &["mp3"])
            .pick_files()
        {
            self.add_paths(paths);
        }
    }

    fn spawn_cut(&mut self, ctx: &egui::Context, only_new: bool) {
        self.stop();
        let jobs: Vec<(usize, PathBuf)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !only_new || e.clips.is_empty())
            .map(|(i, e)| (i, e.path.clone()))
            .collect();
        if jobs.is_empty() {
            return;
        }
        for e in &mut self.entries {
            e.error = None;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.job_errors.clear();
        self.ok_count = 0;
        self.busy = Some(Busy {
            kind: JobKind::Cut,
            done: 0,
            total: jobs.len(),
        });
        let len = self.seg_len;
        let n = self.clips_per_file;
        let ctx = ctx.clone();
        thread::spawn(move || {
            // Cutting only needs each file's length, so no audio is decoded, and
            // the files are processed on several threads at once.
            let next = AtomicUsize::new(0);
            let workers = thread::available_parallelism()
                .map(|c| c.get())
                .unwrap_or(4)
                .clamp(1, 8)
                .min(jobs.len());
            thread::scope(|sc| {
                for _ in 0..workers {
                    let tx = tx.clone();
                    let ctx = ctx.clone();
                    let jobs = &jobs;
                    let next = &next;
                    sc.spawn(move || loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((idx, path)) = jobs.get(i) else {
                            break;
                        };
                        let result = probe_frames(path)
                            .map(|(total, sr)| make_specs(total, sr, len, n));
                        let _ = tx.send(Msg::Cut { idx: *idx, result });
                        ctx.request_repaint();
                    });
                }
            });
            let _ = tx.send(Msg::Finished);
            ctx.request_repaint();
        });
    }

    /// Read the track list of the link in the popup (no download yet).
    fn spawn_fetch(&mut self, ctx: &egui::Context) {
        let url = self
            .dl
            .url
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string();
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            self.dl.error = Some("Paste a YouTube / YouTube Music link (https://…) first.".into());
            return;
        }
        self.dl.error = None;
        self.dl.tracks.clear();
        self.dl.playlist_title.clear();
        self.dl.fetching = true;
        let (tx, rx) = mpsc::channel();
        self.dl.fetch_rx = Some(rx);
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = tx.send(fetch_playlist(&url));
            ctx.request_repaint();
        });
    }

    fn poll_fetch(&mut self) {
        let res = match &self.dl.fetch_rx {
            Some(rx) => rx.try_recv(),
            None => return,
        };
        if let Ok(res) = res {
            self.dl.fetch_rx = None;
            self.dl.fetching = false;
            match res {
                Ok((title, tracks)) => {
                    self.dl.from = 1;
                    self.dl.to = tracks.len();
                    self.dl.playlist_title = title;
                    self.dl.tracks = tracks;
                }
                Err(e) => self.dl.error = Some(e),
            }
        }
    }

    /// Download the selected tracks one by one (stoppable); cutting starts when done.
    fn spawn_download(&mut self, ctx: &egui::Context) {
        let picked: Vec<RemoteTrack> = self
            .dl
            .tracks
            .iter()
            .filter(|t| t.selected)
            .cloned()
            .collect();
        if picked.is_empty() {
            self.dl.error = Some("Select at least one track.".into());
            return;
        }
        self.stop();
        let dir = std::env::temp_dir().join("mp3clipper_downloads");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.dl.error = Some(format!("Cannot create download folder: {e}"));
            return;
        }
        self.dl.error = None;
        self.dl.current.clear();
        self.dl_stop.store(false, Ordering::Relaxed);
        let stop = self.dl_stop.clone();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.job_errors.clear();
        self.ok_count = 0;
        self.busy = Some(Busy {
            kind: JobKind::Download,
            done: 0,
            total: picked.len(),
        });
        self.status = format!("Downloading {} track(s)…", picked.len());
        let ctx = ctx.clone();
        let workers = self.dl.workers.clamp(1, 8).min(picked.len());
        thread::spawn(move || {
            // Several tracks download at once; each worker takes the next track in the list.
            let next = AtomicUsize::new(0);
            thread::scope(|sc| {
                for _ in 0..workers {
                    let tx = tx.clone();
                    let ctx = ctx.clone();
                    let (picked, dir, stop, next) = (&picked, &dir, &stop, &next);
                    sc.spawn(move || loop {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(t) = picked.get(i) else {
                            break;
                        };
                        let _ = tx.send(Msg::TrackStart(t.title.clone()));
                        ctx.request_repaint();
                        match download_one(&t.id, dir, stop) {
                            Ok(Some(path)) => {
                                let _ = tx.send(Msg::TrackDone {
                                    path: Some(path),
                                    err: None,
                                });
                            }
                            Ok(None) => break, // stopped
                            Err(e) => {
                                let _ = tx.send(Msg::TrackDone {
                                    path: None,
                                    err: Some(format!("{}: {e}", t.title)),
                                });
                            }
                        }
                        ctx.request_repaint();
                    });
                }
            });
            let _ = tx.send(Msg::Finished);
            ctx.request_repaint();
        });
    }

    /// The YouTube Downloader popup.
    fn dl_window(&mut self, ctx: &egui::Context) {
        if !self.dl.open {
            return;
        }
        let downloading = matches!(self.busy.as_ref().map(|b| b.kind), Some(JobKind::Download));
        let busy_any = self.busy.is_some();
        let (done, total) = self
            .busy
            .as_ref()
            .map(|b| (b.done, b.total))
            .unwrap_or((0, 0));
        let mut open = true;
        let mut do_fetch = false;
        let mut do_download = false;
        let mut do_stop = false;

        let frame = egui::Frame::window(&ctx.style())
            .fill(CARD)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .rounding(Rounding::same(14.0))
            .inner_margin(Margin::same(18.0));

        // Fixed size that always fits inside the app window (the frame adds ~36 px of margin).
        let screen = ctx.screen_rect();
        let win_size = egui::vec2(
            (screen.width() - 80.0).clamp(380.0, 640.0),
            (screen.height() - 90.0).clamp(300.0, 620.0),
        );

        egui::Window::new("YouTube Downloader")
            .title_bar(false)
            .frame(frame)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .fixed_size(win_size)
            .show(ctx, |ui| {
                let dl = &mut self.dl;

                // ── Header ──
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new("YouTube Downloader")
                                .size(22.0)
                                .strong()
                                .color(Color32::WHITE),
                        );
                        ui.label(
                            RichText::new("Songs, albums and playlists from YouTube or YouTube Music")
                                .color(TEXT_DIM),
                        );
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::TOP), |ui| {
                        if ui.add(small_button("✕")).on_hover_text("Close").clicked() {
                            open = false;
                        }
                    });
                });
                ui.add_space(10.0);

                // ── Link + load ──
                ui.add_enabled_ui(!busy_any && !dl.fetching, |ui| {
                    ui.horizontal(|ui| {
                        let resp = ui.add(
                            egui::TextEdit::singleline(&mut dl.url)
                                .hint_text("Paste a link…")
                                .desired_width((ui.available_width() - 130.0).max(100.0)),
                        );
                        let enter =
                            resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        if ui
                            .add_sized([120.0, 34.0], big_button("Load tracks", ACCENT))
                            .clicked()
                            || enter
                        {
                            do_fetch = true;
                        }
                    });
                });

                if dl.fetching {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new("Reading playlist…").color(TEXT_DIM));
                    });
                }
                if let Some(e) = &dl.error {
                    ui.colored_label(Color32::from_rgb(255, 125, 125), e.as_str());
                }
                if dl.tracks.is_empty() && !dl.fetching && dl.error.is_none() {
                    ui.add_space(24.0);
                    ui.vertical_centered(|ui| {
                        ui.label(RichText::new("🎶").size(36.0));
                        ui.label(RichText::new("No tracks loaded yet").strong());
                        ui.label(
                            RichText::new("Paste a link above and click “Load tracks”.")
                                .color(TEXT_DIM),
                        );
                    });
                    ui.add_space(24.0);
                }

                if !dl.tracks.is_empty() {
                    ui.add_space(6.0);
                    let n = dl.tracks.len();
                    let picked = dl.tracks.iter().filter(|t| t.selected).count();

                    // ── Playlist title ──
                    ui.horizontal(|ui| {
                        let title = if dl.playlist_title.is_empty() {
                            "Tracks".to_string()
                        } else {
                            dl.playlist_title.clone()
                        };
                        ui.label(RichText::new(title).strong().size(17.0));
                        ui.label(
                            RichText::new(format!(" {n} "))
                                .color(Color32::WHITE)
                                .background_color(ACCENT)
                                .strong(),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(format!("{picked} selected")).color(TEXT_DIM));
                        });
                    });

                    // ── Range ──
                    let mut c_from = false;
                    let mut c_to = false;
                    let mut all = false;
                    let mut none = false;
                    egui::Frame::none()
                        .fill(BG_DARK)
                        .rounding(Rounding::same(10.0))
                        .inner_margin(Margin::symmetric(12.0, 8.0))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.add_enabled_ui(!busy_any, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Download track");
                                    c_from = ui
                                        .add(egui::DragValue::new(&mut dl.from).range(1..=n))
                                        .changed();
                                    ui.label("to track");
                                    c_to = ui
                                        .add(egui::DragValue::new(&mut dl.to).range(1..=n))
                                        .changed();
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            none = ui.add(small_button("None")).clicked();
                                            all = ui.add(small_button("All")).clicked();
                                        },
                                    );
                                });
                            });
                        });
                    if all {
                        dl.from = 1;
                        dl.to = n;
                        c_from = true;
                    }
                    if c_from && dl.from > dl.to {
                        dl.to = dl.from;
                    }
                    if c_to && dl.to < dl.from {
                        dl.from = dl.to;
                    }
                    if c_from || c_to {
                        let (a, b) = (dl.from, dl.to);
                        for (i, t) in dl.tracks.iter_mut().enumerate() {
                            t.selected = i + 1 >= a && i + 1 <= b;
                        }
                    }
                    if none {
                        for t in dl.tracks.iter_mut() {
                            t.selected = false;
                        }
                    }

                    // ── Track list ──
                    let footer_h = if downloading { 135.0 } else { 100.0 };
                    let list_h = (ui.available_height() - footer_h).max(120.0);
                    egui::Frame::none()
                        .fill(BG_DARK)
                        .rounding(Rounding::same(10.0))
                        .inner_margin(Margin::same(6.0))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            egui::ScrollArea::vertical()
                                .max_height(list_h)
                                .auto_shrink([false, false])
                                .show(ui, |ui| {
                                    ui.add_enabled_ui(!busy_any, |ui| {
                                        for (i, t) in dl.tracks.iter_mut().enumerate() {
                                            let fill = if t.selected {
                                                ACCENT.gamma_multiply(0.16)
                                            } else if i % 2 == 0 {
                                                Color32::TRANSPARENT
                                            } else {
                                                Color32::from_white_alpha(4)
                                            };
                                            egui::Frame::none()
                                                .fill(fill)
                                                .rounding(Rounding::same(6.0))
                                                .inner_margin(Margin::symmetric(8.0, 3.0))
                                                .show(ui, |ui| {
                                                    ui.set_width(ui.available_width());
                                                    ui.horizontal(|ui| {
                                                        ui.checkbox(&mut t.selected, "");
                                                        ui.label(
                                                            RichText::new(format!("{:>3}", i + 1))
                                                                .monospace()
                                                                .color(TEXT_DIM),
                                                        );
                                                        ui.scope(|ui| {
                                                            ui.set_max_width(
                                                                (ui.available_width() - 70.0)
                                                                    .max(40.0),
                                                            );
                                                            ui.add(
                                                                egui::Label::new(RichText::new(
                                                                    &t.title,
                                                                ))
                                                                .truncate(),
                                                            );
                                                        });
                                                        ui.with_layout(
                                                            egui::Layout::right_to_left(
                                                                egui::Align::Center,
                                                            ),
                                                            |ui| {
                                                                ui.label(
                                                                    RichText::new(&t.duration)
                                                                        .monospace()
                                                                        .color(TEXT_DIM),
                                                                );
                                                            },
                                                        );
                                                    });
                                                });
                                        }
                                    });
                                });
                        });

                    // ── Footer: download / progress + stop ──
                    ui.add_space(8.0);
                    if downloading {
                        let frac = if total > 0 { done as f32 / total as f32 } else { 0.0 };
                        ui.add(
                            egui::ProgressBar::new(frac)
                                .fill(ACCENT)
                                .animate(true)
                                .text(format!("{done}/{total}")),
                        );
                        if !dl.current.is_empty() {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(format!("Downloading: {}", dl.current))
                                        .color(TEXT_DIM),
                                )
                                .truncate(),
                            );
                        }
                        let w = ui.available_width();
                        if ui
                            .add_sized(
                                [w, 36.0],
                                big_button("⏹  Stop", Color32::from_rgb(200, 70, 80)),
                            )
                            .clicked()
                        {
                            do_stop = true;
                        }
                    } else {
                        ui.horizontal(|ui| {
                            ui.label("Parallel downloads");
                            ui.add(egui::DragValue::new(&mut dl.workers).range(1..=8));
                            ui.label(
                                RichText::new("more is faster; too many can get rate-limited")
                                    .small()
                                    .color(TEXT_DIM),
                            );
                        });
                        let w = ui.available_width();
                        let label = format!("⬇  Download {picked} track(s) & cut");
                        if ui
                            .add_enabled_ui(picked > 0 && !busy_any, |ui| {
                                ui.add_sized([w, 38.0], big_button(&label, ACCENT))
                            })
                            .inner
                            .clicked()
                        {
                            do_download = true;
                        }
                    }
                }
            });

        self.dl.open = open;
        if do_fetch {
            self.spawn_fetch(ctx);
        }
        if do_download {
            self.spawn_download(ctx);
        }
        if do_stop {
            self.dl_stop.store(true, Ordering::Relaxed);
        }
    }

    fn spawn_export(&mut self, ctx: &egui::Context) {
        let jobs: Vec<(PathBuf, Vec<ClipSpec>)> = self
            .entries
            .iter()
            .filter(|e| !e.clips.is_empty())
            .map(|e| (e.path.clone(), e.clips.clone()))
            .collect();
        if jobs.is_empty() {
            return;
        }
        let Some(dir) = rfd::FileDialog::new().pick_folder() else {
            return;
        };
        self.stop();
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.job_errors.clear();
        self.ok_count = 0;
        self.playlist_count = None;
        self.export_dir = Some(dir.clone());
        self.busy = Some(Busy {
            kind: JobKind::Export,
            done: 0,
            total: jobs.len(),
        });
        let fade = self.fade;
        let normalize = self.normalize;
        let site = self.site_format;
        let format = if site { Format::Mp3 } else { self.out_format }; // site formatting is always MP3
        self.export_site = site;
        let ctx = ctx.clone();
        thread::spawn(move || {
            let used = Mutex::new(HashSet::<String>::new());
            let items = Mutex::new(Vec::<PlaylistItem>::new());
            let next = AtomicUsize::new(0);
            // Several files are decoded/encoded at once (capped to limit memory use).
            let workers = thread::available_parallelism()
                .map(|c| c.get())
                .unwrap_or(2)
                .clamp(1, 4)
                .min(jobs.len());
            thread::scope(|sc| {
                for _ in 0..workers {
                    let tx = tx.clone();
                    let ctx = ctx.clone();
                    let jobs = &jobs;
                    let next = &next;
                    let used = &used;
                    let items = &items;
                    let dir = &dir;
                    sc.spawn(move || loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((path, specs)) = jobs.get(i) else {
                            break;
                        };
                        let err = match export_entry(path, specs, fade, normalize, dir, format, site, used) {
                            Ok((mut v, warn)) => {
                                items.lock().unwrap().append(&mut v);
                                warn.map(|w| format!("saved, but {w}"))
                            }
                            Err(e) => Some(e),
                        };
                        let _ = tx.send(Msg::Exported {
                            name: file_name(path),
                            err,
                        });
                        ctx.request_repaint();
                    });
                }
            });
            if site {
                let items = items.into_inner().unwrap_or_default();
                match update_playlist(&dir, &items) {
                    Ok(n) => {
                        let _ = tx.send(Msg::PlaylistOk(n));
                    }
                    Err(e) => {
                        let _ = tx.send(Msg::PlaylistErr(e));
                    }
                }
            }
            let _ = tx.send(Msg::Finished);
            ctx.request_repaint();
        });
    }

    fn poll_messages(&mut self) {
        let mut msgs = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(m) = rx.try_recv() {
                msgs.push(m);
            }
        }
        for m in msgs {
            match m {
                Msg::Cut { idx, result } => {
                    if let Some(b) = &mut self.busy {
                        b.done += 1;
                    }
                    if let Some(entry) = self.entries.get_mut(idx) {
                        match result {
                            Ok(specs) => {
                                entry.clips = specs;
                                entry.error = None;
                                self.ok_count += 1;
                            }
                            Err(e) => {
                                entry.clips.clear();
                                entry.error = Some(e.clone());
                                self.job_errors.push(format!("{}: {e}", file_name(&entry.path)));
                            }
                        }
                    }
                }
                Msg::Exported { name, err } => {
                    if let Some(b) = &mut self.busy {
                        b.done += 1;
                    }
                    match err {
                        Some(e) => self.job_errors.push(format!("{name}: {e}")),
                        None => self.ok_count += 1,
                    }
                }
                Msg::TrackStart(name) => self.dl.current = name,
                Msg::TrackDone { path, err } => {
                    if let Some(b) = &mut self.busy {
                        b.done += 1;
                    }
                    if let Some(p) = path {
                        self.ok_count += 1;
                        self.add_paths(vec![p]);
                    }
                    if let Some(e) = err {
                        self.job_errors.push(e);
                    }
                }
                Msg::PlaylistOk(n) => self.playlist_count = Some(n),
                Msg::PlaylistErr(e) => self.job_errors.push(e),
                Msg::Finished => {
                    let kind = self.busy.as_ref().map(|b| b.kind);
                    let errs = self.job_errors.len();
                    let base = match kind {
                        Some(JobKind::Cut) => {
                            format!("Cut segments for {} file(s).", self.ok_count)
                        }
                        Some(JobKind::Export) => {
                            let mut m = format!(
                                "Exported clips from {} file(s) to {}.",
                                self.ok_count,
                                self.export_dir
                                    .as_ref()
                                    .map(|d| d.display().to_string())
                                    .unwrap_or_default()
                            );
                            if self.export_site {
                                match (self.playlist_count, &self.export_dir) {
                                    (Some(n), Some(d)) => m.push_str(&format!(
                                        " playlist.json rewritten with {n} track(s): {}",
                                        d.join("playlist.json").display()
                                    )),
                                    _ => m.push_str(" playlist.json was NOT written."),
                                }
                            }
                            m
                        }
                        Some(JobKind::Download) => {
                            if self.ok_count > 0 {
                                self.pending_auto_cut = true;
                            }
                            self.dl.current.clear();
                            let stopped = self.dl_stop.load(Ordering::Relaxed);
                            format!(
                                "Downloaded {} track(s){}.",
                                self.ok_count,
                                if stopped { " (stopped)" } else { "" }
                            )
                        }
                        None => String::new(),
                    };
                    self.status = if errs == 0 {
                        base
                    } else {
                        format!("{base} {errs} error(s), first: {}", self.job_errors[0])
                    };
                    self.busy = None;
                    self.rx = None;
                }
            }
        }
    }

    fn play(&mut self, entry_idx: usize, clip_idx: usize) {
        self.stop();
        let Some(entry) = self.entries.get(entry_idx) else {
            return;
        };
        let Some(spec) = entry.clips.get(clip_idx).copied() else {
            return;
        };
        let path = entry.path.clone();
        let label = format!("{} — clip #{:02}", file_name(&path), clip_idx + 1);
        let audio = match decode_mp3(&path, Some(spec.start + spec.seg)) {
            Ok(a) => a,
            Err(e) => {
                self.status = format!("Cannot preview: {e}");
                return;
            }
        };
        let clip = build_clip(&audio, spec, self.fade, self.normalize);
        let len = clip.samples.len() as f32 / (clip.channels as f32 * clip.sample_rate as f32);
        let (stream, handle) = match OutputStream::try_default() {
            Ok(v) => v,
            Err(e) => {
                self.status = format!("No audio output: {e}");
                return;
            }
        };
        let sink = match Sink::try_new(&handle) {
            Ok(s) => s,
            Err(e) => {
                self.status = format!("Playback error: {e}");
                return;
            }
        };
        let mut player = Player {
            _stream: stream,
            handle,
            sink,
            samples: clip.samples,
            channels: clip.channels,
            sample_rate: clip.sample_rate,
            entry: (entry_idx, clip_idx),
            label,
            len,
            offset: 0.0,
            started: Instant::now(),
            paused: false,
            paused_pos: 0.0,
        };
        match player.start_from(0.0) {
            Ok(()) => self.player = Some(player),
            Err(e) => self.status = format!("Playback error: {e}"),
        }
    }

    fn stop(&mut self) {
        if let Some(p) = self.player.take() {
            p.sink.stop();
        }
        self.seek_drag = None;
    }

    /// Pick a new random start for one clip (same length, avoiding the file's other clips).
    fn reroll(&mut self, ei: usize, ci: usize) {
        let was_loaded = self.player.as_ref().map(|p| p.entry) == Some((ei, ci));
        let msg;
        {
            let Some(entry) = self.entries.get_mut(ei) else {
                return;
            };
            let Some(spec) = entry.clips.get(ci).copied() else {
                return;
            };
            let max_start = spec.total.saturating_sub(spec.seg);
            if max_start == 0 {
                self.status = "This clip already covers the whole file, so there is nothing to re-roll.".into();
                return;
            }
            let others: Vec<usize> = entry
                .clips
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != ci)
                .map(|(_, c)| c.start)
                .collect();
            let mut rng = rand::thread_rng();
            let mut pick = None;
            for _ in 0..500 {
                let s = rng.gen_range(0..=max_start);
                if s != spec.start && others.iter().all(|&o| s + spec.seg <= o || o + spec.seg <= s) {
                    pick = Some(s);
                    break;
                }
            }
            let new_start = match pick {
                Some(s) => s,
                None => rng.gen_range(0..=max_start),
            };
            entry.clips[ci].start = new_start;
            msg = format!(
                "New cut for {} #{:02}: starts at {}",
                file_name(&entry.path),
                ci + 1,
                fmt_time(entry.clips[ci].start_secs())
            );
        }
        self.status = msg;
        if was_loaded {
            // Keep auditioning: play the new cut straight away.
            self.play(ei, ci);
        }
    }
}

// ───────────────────────────── look & feel ─────────────────────────────

use egui::{Color32, Margin, RichText, Rounding, Stroke};

const BG: Color32 = Color32::from_rgb(16, 17, 24);
const BG_DARK: Color32 = Color32::from_rgb(11, 12, 17);
const CARD: Color32 = Color32::from_rgb(26, 28, 39);
const BORDER: Color32 = Color32::from_rgb(46, 50, 68);
const ACCENT: Color32 = Color32::from_rgb(124, 92, 255);
const ACCENT2: Color32 = Color32::from_rgb(36, 190, 160);
const TEXT_DIM: Color32 = Color32::from_rgb(142, 148, 172);
const BTN: Color32 = Color32::from_rgb(46, 50, 70);

fn setup_style(ctx: &egui::Context) {
    use egui::{FontFamily, FontId, TextStyle};
    ctx.style_mut(|style| {
        style.visuals = egui::Visuals::dark();
        let r = Rounding::same(8.0);
        {
            let v = &mut style.visuals;
            v.panel_fill = BG;
            v.window_fill = CARD;
            v.extreme_bg_color = BG_DARK;
            v.faint_bg_color = CARD;
            v.selection.bg_fill = ACCENT;
            v.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
            v.hyperlink_color = ACCENT2;
            v.slider_trailing_fill = true;

            let w = &mut v.widgets;
            for wv in [
                &mut w.noninteractive,
                &mut w.inactive,
                &mut w.hovered,
                &mut w.active,
                &mut w.open,
            ] {
                wv.rounding = r;
            }
            w.noninteractive.bg_fill = CARD;
            w.noninteractive.weak_bg_fill = CARD;
            w.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
            w.noninteractive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(205, 209, 226));

            w.inactive.bg_fill = BTN;
            w.inactive.weak_bg_fill = BTN;
            w.inactive.bg_stroke = Stroke::NONE;
            w.inactive.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(226, 229, 243));

            w.hovered.bg_fill = Color32::from_rgb(64, 70, 98);
            w.hovered.weak_bg_fill = Color32::from_rgb(64, 70, 98);
            w.hovered.bg_stroke = Stroke::new(1.0_f32, ACCENT);
            w.hovered.fg_stroke = Stroke::new(1.5_f32, Color32::WHITE);

            w.active.bg_fill = ACCENT;
            w.active.weak_bg_fill = ACCENT;
            w.active.bg_stroke = Stroke::new(1.0_f32, ACCENT);
            w.active.fg_stroke = Stroke::new(2.0_f32, Color32::WHITE);

            w.open.bg_fill = BTN;
            w.open.weak_bg_fill = BTN;
            w.open.bg_stroke = Stroke::new(1.0_f32, BORDER);
            w.open.fg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(226, 229, 243));
        }

        style.text_styles = [
            (TextStyle::Heading, FontId::new(26.0, FontFamily::Proportional)),
            (TextStyle::Body, FontId::new(15.0, FontFamily::Proportional)),
            (TextStyle::Button, FontId::new(15.0, FontFamily::Proportional)),
            (TextStyle::Small, FontId::new(12.5, FontFamily::Proportional)),
            (TextStyle::Monospace, FontId::new(14.0, FontFamily::Monospace)),
        ]
        .into_iter()
        .collect();

        style.spacing.item_spacing = egui::vec2(10.0, 8.0);
        style.spacing.button_padding = egui::vec2(14.0, 7.0);
        style.spacing.interact_size.y = 30.0;
    });
}

/// A rounded "card" container that fills the available width.
fn card<R>(ui: &mut egui::Ui, stroke: Color32, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    egui::Frame::none()
        .fill(CARD)
        .rounding(Rounding::same(12.0))
        .stroke(Stroke::new(1.0_f32, stroke))
        .inner_margin(Margin::same(14.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

fn big_button(text: &str, fill: Color32) -> egui::Button<'static> {
    egui::Button::new(RichText::new(text).strong().color(Color32::WHITE))
        .fill(fill)
        .rounding(Rounding::same(10.0))
        .min_size(egui::vec2(0.0, 38.0))
}

fn small_button(text: &str) -> egui::Button<'static> {
    egui::Button::new(text.to_string()).min_size(egui::vec2(32.0, 26.0))
}

/// A rounded textured rectangle (egui's plain image shapes can't round their corners).
fn rounded_image_shape(
    rect: egui::Rect,
    radius: f32,
    tex: egui::TextureId,
    uv: egui::Rect,
) -> egui::Shape {
    use egui::epaint::{Mesh, Vertex};
    use std::f32::consts::{FRAC_PI_2, PI};

    let radius = radius.min(rect.width() / 2.0).min(rect.height() / 2.0);
    let segs = 8;
    let corners = [
        (egui::pos2(rect.min.x + radius, rect.min.y + radius), PI),
        (egui::pos2(rect.max.x - radius, rect.min.y + radius), 1.5 * PI),
        (egui::pos2(rect.max.x - radius, rect.max.y - radius), 0.0),
        (egui::pos2(rect.min.x + radius, rect.max.y - radius), FRAC_PI_2),
    ];
    let mut pts: Vec<egui::Pos2> = Vec::new();
    for (c, start) in corners {
        for i in 0..=segs {
            let a = start + (i as f32 / segs as f32) * FRAC_PI_2;
            pts.push(egui::pos2(c.x + radius * a.cos(), c.y + radius * a.sin()));
        }
    }

    let to_uv = |p: egui::Pos2| {
        egui::pos2(
            uv.min.x + (p.x - rect.min.x) / rect.width().max(1.0) * uv.width(),
            uv.min.y + (p.y - rect.min.y) / rect.height().max(1.0) * uv.height(),
        )
    };
    let mut mesh = Mesh::with_texture(tex);
    let center = rect.center();
    mesh.vertices.push(Vertex {
        pos: center,
        uv: to_uv(center),
        color: Color32::WHITE,
    });
    for p in &pts {
        mesh.vertices.push(Vertex {
            pos: *p,
            uv: to_uv(*p),
            color: Color32::WHITE,
        });
    }
    let n = pts.len() as u32;
    for i in 0..n {
        mesh.indices.extend_from_slice(&[0, 1 + i, 1 + (i + 1) % n]);
    }
    egui::Shape::mesh(mesh)
}

/// A song's card. If the song has album art, it is drawn (blurred) behind the content.
fn song_card<R>(
    ui: &mut egui::Ui,
    stroke: Color32,
    cover: Option<&egui::TextureHandle>,
    add: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    // Reserve a paint slot *behind* the content, fill it once the card's size is known.
    let slot = ui.painter().add(egui::Shape::Noop);
    let out = egui::Frame::none()
        .inner_margin(Margin::same(14.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        });
    let rect = out.response.rect;
    let rounding = Rounding::same(12.0);

    let mut shapes = vec![egui::Shape::rect_filled(rect, rounding, CARD)];
    if let Some(tex) = cover {
        let [tw, th] = tex.size();
        let tex_aspect = tw as f32 / th.max(1) as f32;
        let card_aspect = rect.width() / rect.height().max(1.0);
        // Crop the texture so it covers the card without stretching.
        let uv = if tex_aspect > card_aspect {
            let f = card_aspect / tex_aspect;
            egui::Rect::from_min_max(
                egui::pos2((1.0 - f) / 2.0, 0.0),
                egui::pos2((1.0 + f) / 2.0, 1.0),
            )
        } else {
            let f = tex_aspect / card_aspect;
            egui::Rect::from_min_max(
                egui::pos2(0.0, (1.0 - f) / 2.0),
                egui::pos2(1.0, (1.0 + f) / 2.0),
            )
        };
        shapes.push(rounded_image_shape(rect, 12.0, tex.id(), uv));
        // Darken so the text stays readable on bright covers.
        shapes.push(egui::Shape::rect_filled(
            rect,
            rounding,
            Color32::from_black_alpha(150),
        ));
    }
    shapes.push(egui::Shape::rect_stroke(
        rect,
        rounding,
        Stroke::new(1.0_f32, stroke),
    ));
    ui.painter().set(slot, egui::Shape::Vec(shapes));
    out.inner
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_messages();
        self.poll_fetch();
        self.poll_covers(ctx);

        // Keep the play bar moving while a clip is playing.
        if let Some(p) = &self.player {
            if !p.paused && !p.finished() {
                ctx.request_repaint_after(Duration::from_millis(33));
            }
        }

        // Drag & drop MP3 files onto the window.
        if self.busy.is_none() {
            let dropped: Vec<PathBuf> = ctx.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .filter_map(|f| f.path.clone())
                    .collect()
            });
            if !dropped.is_empty() {
                self.add_paths(dropped);
            }
        }
        let hovering_files = ctx.input(|i| !i.raw.hovered_files.is_empty());

        let busy = self.busy.is_some();
        let any_clips = self.entries.iter().any(|e| !e.clips.is_empty());
        let has_entries = !self.entries.is_empty();

        let mut do_add = false;
        let mut do_clear = false;
        let mut do_cut = false;
        let mut do_export = false;
        let mut do_open_dl = false;
        let mut action: Option<Action> = None;
        let mut paction: Option<PlayerAction> = None;

        // ── Status bar (very bottom) ──
        egui::TopBottomPanel::bottom("status")
            .frame(
                egui::Frame::none()
                    .fill(BG_DARK)
                    .inner_margin(Margin::symmetric(16.0, 8.0)),
            )
            .show(ctx, |ui| {
                let l = self.status.to_lowercase();
                let is_err = l.contains("error")
                    || l.contains("failed")
                    || l.contains("not written")
                    || l.contains("cannot");
                let color = if is_err {
                    Color32::from_rgb(255, 125, 125)
                } else {
                    TEXT_DIM
                };
                ui.label(RichText::new(&self.status).color(color));
            });

        // ── Play bar: pause/play, seek, stop ──
        if let Some(p) = &self.player {
            egui::TopBottomPanel::bottom("playbar")
                .frame(
                    egui::Frame::none()
                        .fill(CARD)
                        .stroke(Stroke::new(1.0_f32, BORDER))
                        .inner_margin(Margin::symmetric(16.0, 10.0)),
                )
                .show(ctx, |ui| {
                    ui.label(RichText::new(format!("Now playing · {}", p.label)).strong());
                    ui.horizontal(|ui| {
                        let icon = if p.finished() || p.paused { "▶" } else { "⏸" };
                        let play_btn = egui::Button::new(
                            RichText::new(icon).size(18.0).color(Color32::WHITE),
                        )
                        .fill(ACCENT)
                        .rounding(Rounding::same(20.0))
                        .min_size(egui::vec2(40.0, 40.0));
                        if ui.add(play_btn).clicked() {
                            paction = Some(PlayerAction::Toggle);
                        }
                        let pos_now = if p.finished() { p.len } else { p.position() };
                        let mut pos = self.seek_drag.unwrap_or(pos_now);
                        ui.label(RichText::new(fmt_time(pos)).monospace());
                        ui.spacing_mut().slider_width = (ui.available_width() - 130.0).max(80.0);
                        let resp = ui.add(
                            egui::Slider::new(&mut pos, 0.0..=p.len.max(0.01)).show_value(false),
                        );
                        if resp.dragged() {
                            self.seek_drag = Some(pos);
                        }
                        if resp.drag_stopped() || (resp.changed() && !resp.dragged()) {
                            paction = Some(PlayerAction::Seek(pos));
                        }
                        ui.label(RichText::new(fmt_time(p.len)).monospace().color(TEXT_DIM));
                        if ui.add(small_button("⏹")).on_hover_text("Stop").clicked() {
                            paction = Some(PlayerAction::Stop);
                        }
                    });
                });
        }

        let playing = self.player.as_ref().map(|p| p.entry);

        // ── Left: options ──
        egui::SidePanel::left("options")
            .resizable(false)
            .exact_width(380.0)
            .frame(egui::Frame::none().fill(BG).inner_margin(Margin::same(16.0)))
            .show(ctx, |ui| {
                // Header
                ui.label(
                    RichText::new("🎵  MP3 Random Clipper")
                        .size(26.0)
                        .strong()
                        .color(Color32::WHITE),
                );
                ui.label(
                    RichText::new("Cut random, faded clips from your tracks")
                        .color(TEXT_DIM),
                );
                ui.add_space(8.0);

                ui.add_enabled_ui(!busy, |ui| {
                    // Settings card
                    card(ui, BORDER, |ui| {
                        ui.horizontal(|ui| {
                            if ui.add(egui::Button::new("📂  Add MP3 files…")).clicked() {
                                do_add = true;
                            }
                            if ui
                                .add_enabled(has_entries, egui::Button::new("Clear list"))
                                .clicked()
                            {
                                do_clear = true;
                            }
                        });
                        ui.add_space(4.0);

                        let max_fade = (self.seg_len / 2.0).max(0.0);
                        self.fade = self.fade.min(max_fade);
                        ui.spacing_mut().slider_width = 120.0;

                        egui::Grid::new("settings")
                            .num_columns(2)
                            .spacing([16.0, 12.0])
                            .show(ui, |ui| {
                                ui.label("Clip length");
                                ui.add(
                                    egui::Slider::new(&mut self.seg_len, 1.0..=300.0)
                                        .suffix(" s")
                                        .clamping(egui::SliderClamping::Always),
                                );
                                ui.end_row();

                                ui.label("Fade in / out");
                                ui.add(
                                    egui::Slider::new(&mut self.fade, 0.0..=max_fade.max(0.001))
                                        .suffix(" s")
                                        .clamping(egui::SliderClamping::Always),
                                );
                                ui.end_row();

                                ui.label("Clips per file");
                                ui.add(
                                    egui::Slider::new(
                                        &mut self.clips_per_file,
                                        1..=MAX_CLIPS_PER_FILE,
                                    )
                                    .clamping(egui::SliderClamping::Always),
                                );
                                ui.end_row();
                            });

                        ui.add_space(4.0);
                        ui.separator();
                        ui.checkbox(&mut self.normalize, "Normalize volume")
                            .on_hover_text("Evens out loudness across clips (about -16 dB RMS, peaks kept below -1 dB). Applies to previews and exports.");
                        ui.checkbox(&mut self.site_format, "Furrest.net Formatting");
                        if !self.site_format {
                            ui.horizontal(|ui| {
                                ui.label("Export as");
                                egui::ComboBox::from_id_salt("export_format")
                                    .width(200.0)
                                    .selected_text(self.out_format.label())
                                    .show_ui(ui, |ui| {
                                        for f in Format::ALL {
                                            ui.selectable_value(&mut self.out_format, f, f.label());
                                        }
                                    });
                            });
                        }
                    });

                    ui.add_space(4.0);
                    ui.add_space(4.0);
                    let w = ui.available_width();
                    if ui
                        .add_enabled_ui(has_entries, |ui| {
                            ui.add_sized([w, 38.0], big_button("🎲  Cut random segments", ACCENT))
                        })
                        .inner
                        .clicked()
                    {
                        do_cut = true;
                    }
                    if ui
                        .add_enabled_ui(any_clips, |ui| {
                            ui.add_sized([w, 38.0], big_button("💾  Export all…", ACCENT2))
                        })
                        .inner
                        .clicked()
                    {
                        do_export = true;
                    }
                });

                // Stays clickable while a job runs, so the popup (and its Stop button) can be reopened.
                {
                    let w = ui.available_width();
                    if ui
                        .add_sized(
                            [w, 38.0],
                            big_button("YouTube Downloader", Color32::from_rgb(200, 60, 70)),
                        )
                        .clicked()
                    {
                        do_open_dl = true;
                    }
                }

                if let Some(b) = &self.busy {
                    let label = match b.kind {
                        JobKind::Cut => "Cutting",
                        JobKind::Export => "Exporting",
                        JobKind::Download => "Downloading",
                    };
                    let frac = if b.total > 0 {
                        b.done as f32 / b.total as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .fill(ACCENT)
                            .animate(true)
                            .text(if b.total == 0 {
                                format!("{label}… {} done", b.done)
                            } else {
                                format!("{label} {}/{}", b.done, b.total)
                            }),
                    );
                }
            });

        // ── Right: song list ──
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(BG_DARK).inner_margin(Margin::same(16.0)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Songs").strong().size(20.0));
                    ui.label(
                        RichText::new(format!(" {} ", self.entries.len()))
                            .color(Color32::WHITE)
                            .background_color(ACCENT)
                            .strong(),
                    );
                });
                ui.add_space(4.0);

                if self.entries.is_empty() {
                    card(ui, if hovering_files { ACCENT } else { BORDER }, |ui| {
                        ui.vertical_centered(|ui| {
                            ui.add_space(40.0);
                            ui.label(RichText::new("🎶").size(40.0));
                            ui.label(RichText::new("Drop MP3 files here").size(18.0).strong());
                            ui.label(RichText::new("or click “Add MP3 files…”").color(TEXT_DIM));
                            ui.add_space(40.0);
                        });
                    });
                }

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for (i, entry) in self.entries.iter().enumerate() {
                            song_card(ui, BORDER, entry.cover.as_ref(), |ui| {
                                ui.horizontal(|ui| {
                                    if ui
                                        .add_enabled(!busy, small_button("🗑"))
                                        .on_hover_text("Remove from list")
                                        .clicked()
                                    {
                                        action = Some(Action::Remove(i));
                                    }
                                    ui.label(RichText::new(file_name(&entry.path)).strong());
                                });

                                if let Some(err) = &entry.error {
                                    ui.colored_label(Color32::from_rgb(255, 125, 125), err.as_str());
                                } else if entry.clips.is_empty() {
                                    ui.label(RichText::new("Not cut yet").italics().color(TEXT_DIM));
                                }

                                for (k, spec) in entry.clips.iter().enumerate() {
                                    let loaded = playing == Some((i, k));
                                    let fill = if loaded {
                                        ACCENT.gamma_multiply(0.22)
                                    } else {
                                        Color32::TRANSPARENT
                                    };
                                    egui::Frame::none()
                                        .fill(fill)
                                        .rounding(Rounding::same(8.0))
                                        .inner_margin(Margin::symmetric(8.0, 4.0))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal(|ui| {
                                                ui.label(
                                                    RichText::new(format!("#{:02}", k + 1))
                                                        .strong()
                                                        .monospace()
                                                        .color(ACCENT),
                                                );
                                                ui.label(format!(
                                                    "starts {}",
                                                    fmt_time(spec.start_secs())
                                                ));
                                                ui.label(
                                                    RichText::new(format!(
                                                        "· {}",
                                                        fmt_time(spec.len_secs())
                                                    ))
                                                    .color(TEXT_DIM),
                                                );
                                                ui.with_layout(
                                                    egui::Layout::right_to_left(egui::Align::Center),
                                                    |ui| {
                                                        if ui
                                                            .add_enabled(!busy, small_button("🔁"))
                                                            .on_hover_text("Pick a new random cut")
                                                            .clicked()
                                                        {
                                                            action = Some(Action::Reroll(i, k));
                                                        }
                                                        if loaded {
                                                            if ui
                                                                .add(small_button("⏹"))
                                                                .on_hover_text("Stop")
                                                                .clicked()
                                                            {
                                                                action = Some(Action::Stop);
                                                            }
                                                        } else if ui
                                                            .add_enabled(!busy, small_button("▶"))
                                                            .on_hover_text("Preview")
                                                            .clicked()
                                                        {
                                                            action = Some(Action::Play(i, k));
                                                        }
                                                    },
                                                );
                                            });
                                        });
                                }
                            });
                            ui.add_space(2.0);
                        }
                    });
            });

        // Deferred actions (avoids borrowing conflicts inside the UI closures).
        match action {
            Some(Action::Play(i, k)) => self.play(i, k),
            Some(Action::Stop) => self.stop(),
            Some(Action::Reroll(i, k)) => self.reroll(i, k),
            Some(Action::Remove(i)) => {
                self.stop();
                if i < self.entries.len() {
                    self.entries.remove(i);
                }
            }
            None => {}
        }
        match paction {
            Some(PlayerAction::Toggle) => {
                if let Some(p) = &mut self.player {
                    p.toggle_pause();
                }
            }
            Some(PlayerAction::Seek(t)) => {
                self.seek_drag = None;
                if let Some(p) = &mut self.player {
                    if let Err(e) = p.start_from(t) {
                        self.status = format!("Seek error: {e}");
                    }
                }
            }
            Some(PlayerAction::Stop) => self.stop(),
            None => {}
        }
        if do_add {
            self.pick_files();
        }
        if do_clear {
            self.stop();
            self.entries.clear();
            self.status = "List cleared.".into();
        }
        if do_cut {
            self.spawn_cut(ctx, false);
        }
        if do_export {
            self.spawn_export(ctx);
        }
        if do_open_dl {
            self.dl.open = true;
        }
        self.dl_window(ctx);
        if self.pending_auto_cut && self.busy.is_none() {
            self.pending_auto_cut = false;
            self.spawn_cut(ctx, true);
        }
        self.spawn_cover_loader(ctx);
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1020.0, 700.0])
            .with_min_inner_size([860.0, 540.0]),
        ..Default::default()
    };
    eframe::run_native(
        "MP3 Random Clipper",
        options,
        Box::new(|cc| {
            setup_style(&cc.egui_ctx);
            Ok(Box::new(App::default()))
        }),
    )
}
