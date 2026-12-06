# HDR Studio

Local Windows 11 HDR grading editor for the NVIDIA RTX 2070. Start **Start HDR Studio.cmd**. Close any old prototype window and launch again to use the new editor.

**Experimental project.** Film and grading controls are checked through their live Qt signal/timer path against actual GPU preview pixels. Stock defaults use fine grain and restrained optical effects; stronger creative settings and effect-size controls are available.

## Set up from source

This repository contains source code. Camera recordings, screenshots, test renders, compiled native modules, downloaded FFmpeg files, and the downloaded DJI LUT are excluded.

1. Install 64-bit Python **3.12**, a MinGW-w64 C++17 toolchain providing `g++`, and NVIDIA drivers with D3D11/NVENC support. The current build scripts target Python 3.12 on Windows.
2. Run `python -m pip install -r requirements.txt`.
3. Install the **FFmpeg 9.1 full shared development package** under `ffmpeg-9.1-full_build-shared/`. The build needs `include/libavcodec/avcodec.h`, import libraries under `lib/`, and DLLs plus `ffmpeg.exe` and `ffprobe.exe` under `bin/`. The project currently expects this version and directory layout; a command-line-only FFmpeg installation is insufficient.
4. Install DJI's official Action 6 D-Log M LUT as described in [assets/README.md](assets/README.md). Keep the exact LUT filename; the application checks its SHA-256.
5. Run `powershell -ExecutionPolicy Bypass -File build_engine.ps1`, then start **Start HDR Studio.cmd**.

The application is developed and tested on an RTX 2070. HDR preview additionally depends on the Windows HDR setting and display capabilities; SDR displays use the tone-mapped preview path. The bundled requirements cover normal use; CPU film-reference validation additionally requires `opencv-python`.

## Editing and export

1. Open a video and select the profile used when it was recorded. BT.709 tags on a DJI file do not establish whether it was recorded in D-Log M.
2. Click **Load preview**. Adjust the twelve grading controls while paused or playing. For Action 6 D-Log M, choose a film stock and adjust its effects. **Before grade** bypasses manual grading and all film effects through the original neutral camera/delivery path. Editing a grade or film control returns to the edited view, and the preview status identifies the active stock or bypass state.
3. Use the timeline or frame buttons to seek. **Mark in** includes the current frame; **Mark out** includes the current frame and ends immediately after it.
4. Save a preset for the grade, or a project for the source, recording profile, grade, trim and export settings.
5. Click **Export HLG**. The default is 75 Mbps, HEVC Main10, 10-bit limited-range Rec.2020/Rec.2100 HLG, at the source resolution and frame rate. Constant-quality encoding is also available; lower CQ means higher quality.

The preview is silent. Exports retain source audio: compatible audio is copied for full clips; trims and incompatible audio are encoded to AAC. Export runs in a separate process with progress and cancellation. Existing files are refused. Temporary files become the final output only after encoding, audio muxing and format/timing checks pass.

## Paused preview inspection

Pause on a frame, then use the mouse wheel over the image to zoom toward the pointer. Drag with the left mouse button to pan. The image stays within its available bounds, and the open-hand cursor shows when panning is available.

- The **Still view** toolbar has minus/plus buttons, a zoom amount relative to Fit, **Fit**, and **1:1**. A value of **1.00×** is the fitted view; **1:1** sets one source pixel per physical display pixel, accounting for Windows display scaling.
- Double-click the image or click **Fit** to center the complete frame. With the preview focused, **+ / −** zoom, **0** fits, and **1** selects native pixels.
- Inspection keeps the same frame and uses full-resolution processing while zoomed. Seeking or stepping retains the inspection view; opening another clip resets it.
- Playback uses the fitted view and disables navigation. Pausing restores your inspection view. Zoom and pan affect only the preview; exported framing and grading remain unchanged.

## Film stocks and effects

Select **Action 6 D-Log M**, load the preview, then select **Gold 200** or **Ektar 100** in the right panel. **None** uses the original grading pipeline. The stocks are artistic film interpretations based on the supplied scripts, with their sensitometry, spatial response, scanner calibration and color rendering ported to native GPU passes.

If Film stock is disabled, use **Use Action 6 D-Log M profile** beneath it for footage recorded in that mode. The button selects the recording profile and loads the open clip's preview, enabling both stocks. The explanation and button disappear once that profile is selected.

- **Gold 200** starts with balanced V2. **Shadow-open V3** applies its complete alternate treatment: bounded 0.6-stop shadow expansion, paired 2.8 toe/shoulder sharpness, +0.75-stop negative exposure, -0.4-stop display exposure, 36-nit gray and 0.03-nit creative black.
- **Ektar 100** retains V2's root-polynomial camera fit, density coupling, fine dual-scale grain, selective OkLab color and HLG highlight rendering. Its current V2 script defaults take precedence over the older render guide.
- **Halation**, **Grain** and **Acutance** have On/Off switches and 0–1000% strength controls; 100% reproduces each stock's supplied default. Above 100% is an optional creative boost. **Halation size** and **Grain size** scale their spatial radius from 0.25× to 4×, independently of strength. The default 1× retains the original stock's spatial response.
- **Film softness** is the optical blend, starting at 82% for Gold and 90% for Ektar. **Softness size** scales its radius from 0.25× to 8×. Acutance acts within the negative; the manual Sharpness control remains separate.
- **Bloom** and **Vignette** start disabled. Bloom has strength, size (Gaussian sigma in pixels at 3840-pixel width) and highlight threshold in nits. Vignette has strength, radius and feather, expressed as fractions of the image's center-to-corner distance.
- Choosing another stock restores its film defaults and retains the manual grade. **Reset film** restores the current stock's defaults, including balanced Gold. **Reset grade** resets only the twelve manual controls.

Editing an effect's amount or size turns it on; setting its amount to zero turns it off. Editing a size when its amount is zero restores that stock's default amount. On/Off switches retain the last positive amount for comparisons. Preset loading and resets preserve their stored switch states, including disabled bloom and vignette. Continuous slider dragging updates the preview without waiting for release.

For a clearly visible grain check, try **Grain 500%**, **Grain size 2×**, then inspect at **1:1**. Use lower strengths for the original fine-grain appearance. Selecting a stock immediately updates the loaded frame; if the recording profile is awaiting reload, the editor applies it automatically while retaining the frame position. The **Load preview** button also retains the current frame when reloading the same clip.

Film processing is available only for confirmed Action 6 D-Log M footage. Changing to another input profile selects None. Grain is repeatable from its saved seed and absolute source-frame number, so full-resolution paused preview and export agree. Reduced-resolution playback uses resolution-scaled film effects; Auto preview may step down to half or quarter resolution. Export always processes full resolution. Full 4K film processing is heavier than the neutral grade; 4K60 real-time playback is not guaranteed.

Presets, projects and export jobs now save a version-2 `film` object with the stock, Gold treatment, effect switches/strengths and grain seed. Version-1 presets and projects reopen with film set to None. The runtime reads packaged model math and the bundled verified DJI LUT; it does not access the original scripts or their old absolute paths. The original render guide's segmented-render instructions are not part of the editor workflow.

## Colour and GPU processing

FFmpeg hardware decoding uses D3D11 on the NVIDIA GPU. HLSL shaders interpret the input and grade in floating-point linear Rec.2020. A bounded 1000-nit FP16 master feeds both the preview and the P010 NVENC encoder. The HLG delivery transform uses a nominal 1000-nit system, 1.2 system gamma and 203-nit reference white. The preview converts the master to FP16 scRGB on HDR displays and tone maps to SDR when Windows reports HDR inactive. The native engine rechecks the output state during rendering.

Normal playback and export perform no CPU frame readbacks. Film intermediates and grain-statistics reductions use FP32 GPU textures; the bounded shared master is FP16. The numerical test suite requests readbacks explicitly to compare pixels. Auto preview can reduce processing resolution when frames are dropped; paused Auto preview restores full resolution. Export always processes full resolution.

**Action 6 D-Log M is explicitly approximate.** The application validates the bundled model-specific DJI LUT by SHA-256, derives a monotonic response and neutral-preserving matrix, and retains the existing artistic three-stop highlight expansion. This is not a measured camera IDT. The input selector, projects and exported movie comment record that distinction. This transform is only for the Action 6 profile, not a generic DJI log transform.

The software processing has numerical tests; the monitor has not been instrument-calibrated here. Windows screenshots can clip HDR highlights and cannot establish the appearance of the HDR monitor.

## Supported inputs and current limits

- Limited-range 8-bit or 10-bit 4:2:0 footage that the NVIDIA hardware decoder supports; constant frame rate with valid metadata.
- Rec.709, HLG, PQ, or confirmed Action 6 D-Log M as input. HLG is the current export format.
- Grading controls: exposure, brightness, contrast, saturation, vibrance, highlights, shadows, whites, blacks, temperature, tint and sharpness. Temperature expresses a black-body colour temperature: lower values are warmer.
- Creative LUT import, PQ/SDR export presets, preview audio, advanced scopes, selective colour, dehaze, denoising and batch processing are not implemented.
- Seek operations decode from a preceding keyframe and may take longer on long GOPs. HDR/SDR monitor transitions have a runtime path but have not been exhaustively tested across all displays or disconnections.

## Build and verification

Python 3.12, PySide6, pybind11, NumPy and the installed MinGW C++ toolchain are required. Run `python -m pip install -r requirements.txt`, then `powershell -ExecutionPolicy Bypass -File build_engine.ps1`. The executable launcher runs `app.py`, which loads the editor. The original display and playback prototypes remain in the project for reference.

Native builds are saved under `.native`, and `native-engine.json` selects the most recent successful build. This allows rebuilding while the editor is open. Relaunch the editor to load the new build; an already-open editor retains the engine version it originally loaded. CPU film-reference checks additionally require OpenCV (`python -m pip install opencv-python`); OpenCV is not needed for normal grading or export.

The native build links the local `ffmpeg-9.1-full_build-shared` development package. Its archive was verified against SHA-256 `6bc6f09cd4379ed914489728044c1e0115861a9d47f7a1c07d71b8bec02708d7`. The build comes from [Gyan's FFmpeg builds](https://www.gyan.dev/ffmpeg/builds/); its licenses and distribution documentation are included in that directory. It is a GPL-enabled FFmpeg distribution.

Run the following with an unmodified 4K59.94 Action 6 test clip:

```powershell
python validate_engine.py 'path-to-clip.MP4'
python validate_workflow.py 'path-to-clip.MP4'
python validate_editor.py 'path-to-clip.MP4' 60
python validate_gui_export.py 'path-to-clip.MP4'
python validate_film.py 'path-to-clip.MP4'
python validate_film_editor.py 'path-to-clip.MP4'
python validate_preview.py 'path-to-clip.MP4'
python validate_controls.py 'path-to-clip.MP4'
python validate_workflow.py 'path-to-clip.MP4' gold200
python validate_workflow.py 'path-to-clip.MP4' ektar100
```

`film-results.json` records uncompressed GPU/CPU HLG comparison errors and grain statistics. `film-editor-results.json` covers film UI behavior, compatibility, Auto playback and a real film-enabled GUI export. Stock-specific workflow reports cover audio, trim timing, cancellation and overwrite refusal. Tests use separate output directories and never alter the original reference scripts or recordings.

`preview-results.json` covers wheel zoom, drag panning, cursor anchoring, native-pixel viewing with display scaling, bounds after resizing, playback/pause behavior, GPU preview pixel agreement and unchanged full-resolution film masters and export pixels. Preview readbacks are requested explicitly by this test; ordinary navigation performs none.

`controls-results.json` records rendered pixel differences for both stock selections, Gold shadow-open, every effect amount/size/switch, the grain seed, and all twelve manual controls with and without a film stock. These checks use normal Qt events without calling `apply_grade` directly. They also cover continuous edits, effect activation, exiting Before view, old preset compatibility and profile reloads retaining the current frame.

With default film effects on the RTX 2070, a 360-frame 3840×2160/59.94 HLG export measured approximately **17.1 fps for Gold 200** and **12.1 fps for Ektar 100**, excluding engine setup and audio muxing. Uncompressed film comparisons across neutral ramps, color patches, edges and sampled DJI frames were below 0.07 of a 10-bit HLG code on average, with 99th-percentile errors below 0.18 codes. These comparisons used grain disabled; separate checks verified grain amplitude, channel correlation, spatial correlation and repeatability against the CPU reference. Encoded Ektar output agreed with the full-resolution preview master within approximately 3.15 luma codes on average at the default 75 Mbps.

`validation-results.json`, `workflow-results.json` and `editor-results.json` contain measured results from this machine. Tests cover all grading controls, camera-transform invariants, before/after comparison, output pixel agreement with the HLG reference, Main10 and colour tags, exact frame timing, seeking, audio retention, trimmed CQ export, cancellation, refusal to overwrite, project reopening, the real GUI export path, and playback without frame readbacks. Test artifacts are written into uniquely named local directories; original recordings are not modified.

On the RTX 2070, the 60-second half-resolution UI test measured 59.83 frame submissions per second, including clip-loop seeks, with zero skipped frames or readbacks. Paused update calls took at most 6.5 ms in that run. A short 120-frame 4K D-Log M-to-HLG export measured 64.9 fps; this excludes startup and audio muxing. Decoded HLG output differed from the numerical reference by about 2 of 1024 luma codes on average. These software measurements do not measure physical monitor latency or calibration.
