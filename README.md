# encodelab

Quality-targeted HandBrake encoding: every encode is measured against its source,
so each title gets the smallest file that is visually indistinguishable from the rip.

This is **phase 0** (foundations) of the design: probing sources, cutting sample
clips, building lossless references, and scoring an encode against its source.
Lab mode (phase 1) and the production pipeline (phase 2) build on it.

## How a trial works

1. **Probe** the source with ffprobe (streams, HDR10 / HDR10+ / Dolby Vision, color tags)
   and HandBrake's scan (crop, interlacing).
2. **Cut sample clips** spread through the title, without re-encoding.
3. **Build a lossless reference** for each clip with HandBrake itself: same crop,
   filters and frame rate as the encode, but x265 in lossless mode. Encode and reference
   then differ only in compression.
4. **Encode** each clip with the settings under test.
5. **Score** each encode against its reference, after checking that both have the same
   resolution and frame count:
   - VMAF (4K model for UHD) and VMAF NEG, with mean, harmonic mean, 1% and 5% lows
   - CAMBI banding for the encode and for the source
   - PSNR per channel, including the two color channels VMAF ignores
   - SSIMULACRA2 on every 24th frame
6. **Report** pooled scores, bitrate, projected title size and encode speed as JSON.

Everything is cached under the work folder, so a second trial at another RF reuses the
clips and references.

## Running it

Everything runs in the worker container, which carries HandBrakeCLI, ffmpeg with libvmaf,
and Google's reference `ssimulacra2` tool (built from libjxl).

```bash
cp .env.example .env    # set MEDIA_DIR to your rips folder
docker compose build
docker compose run --rm worker tools
docker compose run --rm worker probe --scan "/media/Some Movie.mkv"
docker compose run --rm worker trial "/media/Some Movie.mkv" --rf 20 --preset slow
```

Useful trial options:

| Option | Meaning |
| --- | --- |
| `--rf 20` | HandBrake constant-quality RF |
| `--preset slow` | x265 speed preset |
| `--encopts 'aq-mode=3:psy-rd=2.0'` | extra x265 options |
| `--filter=--detelecine` | a HandBrake filter (repeatable); every other filter is forced off |
| `--crop 140:140:0:0` / `--no-autocrop` | override HandBrake's autocrop |
| `--clips 10 --clip-seconds 8` | how much of the title to sample |
| `--repeat 2` | encode and score twice to check results reproduce |

Score any two files of the same frames directly:

```bash
docker compose run --rm worker score reference.mkv encode.mkv
```

## Tests

```bash
uv run pytest tests/test_units.py                                  # no tools needed
docker compose run --rm --entrypoint pytest worker /app/tests -m tools -v   # full pipeline
```

The pipeline tests build synthetic sources (a letterboxed 1080p film, a telecined
anamorphic DVD, a UHD HDR10 clip) and check that references are bit-exact, frames
align after filtering, scores reproduce, and misaligned files are rejected.

## Findings so far

- HandBrake's x264 "qp=0" is not lossless (about 71 dB PSNR): HandBrake's rate control
  overrides it. Its FFV1 encoder crashes in 1.11. x265 `lossless=1` is bit-exact, so it
  makes the references.
- Recent ffmpeg converts between color spaces automatically when two compared inputs
  carry different color tags, which silently ruins every metric (22 dB for an
  identical picture). Scoring stamps the reference's tags on both inputs first.
