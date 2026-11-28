# MP3 Cutter
<<<<<<< HEAD
# Slopcoded MP3 Random Cutter
This is a simple program that lets you import audio files and then randomly cut a section of them with a fade in/out and export. 

## Build
```cargo build --release```


# Dependencies

## To build

| Requirement | Notes |
|---|---|
| [Rust](https://rustup.rs) (stable, 2021 edition) | `cargo build --release` |
| C compiler / build tools | Needed by `mp3lame-encoder` to build LAME. On Windows: Visual Studio Build Tools (MSVC) with the "Desktop development with C++" workload |

The included `.cargo/config.toml` statically links the MSVC runtime on Windows, so the built `.exe` doesn't need the VC++ redistributable.

## External Programs

| Program | Required? | Used for |
|---|---|---|
| [`ffmpeg`](https://ffmpeg.org/download.html) | Optional, except for the YouTube downloader | Exporting FLAC, OGG, M4A, Opus and AIFF; converting YouTube audio to MP3 and embedding thumbnails |
| [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) | Only for the YouTube / YouTube Music downloader | Listing playlists and downloading tracks |

The app looks for `ffmpeg` and `yt-dlp` (`.exe` on Windows) in the same folder as the program first, then on `PATH`.

Install on Windows with:

```
winget install yt-dlp
winget install ffmpeg
```

## Notes

- `ffmpeg` and `yt-dlp` are not distributed with this project. Each has its own license.
- Downloading from YouTube may violate its terms of service. Only use it for content you have the right to use.



