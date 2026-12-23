# encodelab

Quality-targeted HandBrake encoding: every encode is measured against its source,
so each title gets the smallest file that is visually indistinguishable from the rip.

Built so far:

- **Phase 0, foundations:** probing sources, cutting sample clips, building lossless
  references, and scoring an encode against its source.
- **Phase 1, lab mode:** sweeping encoder configurations (x265 through HandBrake, AMD
  hardware HEVC through ffmpeg VA-API) over sample titles, and comparing them by BD-rate
  and by the bitrate each needs to meet the quality targets.

The production pipeline (phase 2) builds on both.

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

## Lab mode

An experiment file lists sample titles (with a content class and any HandBrake filters),
encoder configurations, and a quality ladder for each. See
[experiments/encoders.example.toml](experiments/encoders.example.toml); copy it to
`experiments/encoders.toml` (git-ignored) and point it at your rips.

```bash
docker compose run --rm worker lab run /experiments/encoders.toml
docker compose run --rm worker lab report /experiments/encoders.toml --csv /work/encoders.csv
```

Every point (title, config, quality) is stored in `work/lab.db`. A run can be stopped and
resumed, and `lab report` rebuilds the analysis without encoding anything. The report shows,
per title and averaged per content class:

- **BD-rate** against the baseline config for each metric: the average bitrate difference at
  equal quality. -15% means 15% smaller files for the same score.
- **kb/s at targets:** the smallest bitrate that meets every target in `[experiment.targets]`,
  and the RF or QP that produces it.
- **fps:** encode speed.

Hardware encodes read the lossless HandBrake reference, which already carries the crop and
filters, so they are scored against exactly the same frames as x265. The compose file passes
`/dev/dri` into the container for this. On the RX 7700S and Radeon 780M, AMD's HEVC encoder
uses only I- and P-frames (no B-frames), which costs it efficiency against x265.

## Tests

```bash
uv run pytest tests/test_units.py tests/test_lab_units.py          # no tools needed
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
