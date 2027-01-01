# AI nodes and the ML worker

The nodes in the **AI** toolbar run on your GPU through the **ML worker**,
a Python process that Welder starts in the background, in the same way ComfyUI
runs models. The worker never holds up the editor. You press **Run**, keep
working, and the node shows the result when it's ready.

| Node | What it does | Model |
|---|---|---|
| **AlphaGen** | Makes a matte for a clip with no green screen: white is foreground, grey is partial. Outputs the plate with the matte as alpha. | LTX-2.5 + the Alpha Gen IC-LoRA (beta) |
| **LTX** | LTX-2.5 video-to-video with an IC-LoRA. The src clip guides the result. Presets: Pixel Upscaler x2 / x4, Water Simulation, Colorization, Decompression, Deblur, Day to Night, Union Control (depth / edges / pose / as is), Motion Control, Inpaint, Outpaint, Relight, Layout to Render, Clean Plate, Ingredients, Instant Shave, SDR to HDR, Alpha Gen. A style input sets the first frame, and a LoRA stack adds your own LoRAs. | LTX-2.5 + the preset's IC-LoRA |
| **GaussianSplat** | Trains Gaussian splats from a plate and its camera, refining the camera as it trains. Outputs splats for **SplatRender** and the 3D view, plus the refined camera. | none (trained per shot) |
| **Reconstruct** | One pass of MapAnything gives every frame's camera (pose and focal), a depth.Z pass and a coloured point cloud. No training: it's a generalizable model. | MapAnything (Apache 2.0 weights) |
| **Depth** | Video Depth Anything: depth for the whole shot that stays steady from frame to frame (no flicker), as depth.Z. Relative (the scene's shape) or metric (metres). Splits a cut sequence at its cuts. | Video Depth Anything Small (Apache 2.0); Base / Large (non-commercial) |
| **CorridorKey** | CorridorKey 2.0 by Corridor Digital: AI green / blue screen keying that looks at the whole clip, so the matte holds steady and hair, motion blur and glass keep their real colour. An optional hint input (a rough matte) steers it. Outputs the despilled foreground with its matte. | CorridorKey 2.0 (its own licence: free to use on commercial work, not for resale) |
| **TrackMask** | Track and mask: up to 16 objects. Click an object on any frame (Shift+click what isn't it, or drag a box), or find objects from text, and SAM 2.1 masks each one and follows it through the shot, forwards and backwards. Correction keyframes hold the track to a frame you checked; only the frames an edit changes are tracked again. Each object goes into its own channels (alpha by default). | SAM 2.1 (Apache 2.0); OWLv2 for text (Apache 2.0) |
| **GeoGen** | Image to 3D: a textured mesh (PBR base colour, roughness, metallic) of the object in one picture. Geometry like ReadGeo: the 3D view, Scene, SceneRender and Alembic take it; **Save GLB + OBJ** writes the files. The object is cut out by the picture's alpha, the mask input or BiRefNet. NVIDIA only (its own environment, venv-geogen): 24 GB for High at full speed, Draft or GPU memory Low for 12–16 GB. | TRELLIS.2-4B (MIT) + DINOv3 ViT-L (Meta's DINOv3 licence, gated) + BiRefNet (MIT) |
| **NeRF** | A NeRF of the shot, trained with joint camera optimisation. **Train**, then **Render** through any camera. | none (trained per shot) |

Two 3D nodes work without the worker:

* **ReadSplat** reads splat `.ply` files from Welder, Postshot, nerfstudio, Polycam, Luma and other tools.
* **SplatRender** renders splats through a camera over a background, with depth.Z.

## Setting up (once)

1. Open any AI node's properties. The **ML** section shows the worker.
2. Click **Set up ML**. A console window builds the Python environments in
   `%LOCALAPPDATA%\Welder\ml`. This needs about 25 GB of disk, a current
   NVIDIA driver and an internet connection. It installs:
   * `venv`: Python 3.12 and PyTorch 2.8 (CUDA 12.8), with Lightricks' LTX-2
     pipelines and MapAnything.
   * `venv-splat`: Python 3.10 and PyTorch 2.4 (CUDA 12.4), with gsplat's
     prebuilt CUDA kernels for fast splat training.
   * `venv-geogen` (NVIDIA only): Python 3.12 and PyTorch 2.8 (CUDA 12.8) with
     TRELLIS.2's CUDA helpers (FlexGEMM, CuMesh, o-voxel), prebuilt by Welder's GitHub
     workflow, for GeoGen.
   * `venv-corridorkey`: Python 3.12 and PyTorch 2.9.1 (CUDA 12.8) for
     CorridorKey, which needs older numpy and transformers than the others.

   On a PC without an NVIDIA GPU it sets up for the GPU it finds instead (see
   [AMD and Intel GPUs](#amd-and-intel-gpus)).

   It installs [uv](https://astral.sh/uv) to do this if you don't have it. Run
   it again any time: finished steps are kept. Python itself goes in the ML
   home too (`ml\python`), so the whole folder can be copied to another machine
   (see [Machines without internet access](#machines-without-internet-access)).
3. **Gated models (LTX):** sign in at huggingface.co, open each model's page
   (hover a model in the panel to see its link) and accept the licence. Then
   paste a *Read* token from huggingface.co/settings/tokens into **HF token**.
4. Click **Download** next to each model the node lists. Downloads are
   resumable and go to `ml\models`. LTX-2.5 itself is 72 GB (the distilled
   transformer, the Gemma text encoder, VAEs and the upscaler). Each IC-LoRA is
   0.3–1.3 GB.

### AMD and Intel GPUs

**Set up ML** looks at the display adapters Windows lists and installs the PyTorch
build for the best one. NVIDIA (CUDA) runs every AI node. On other GPUs the AI
masking nodes (TrackMask with its text find and matte refiners, and CorridorKey)
run on the GPU, and the rest run on the CPU:

| GPU | How PyTorch reaches it | What runs on the GPU |
|---|---|---|
| NVIDIA GeForce / RTX | CUDA 12.8 | everything |
| Intel Arc (A- and B-series, Core Ultra graphics) | PyTorch's XPU build | TrackMask, text find, the matte refiners, CorridorKey, Depth |
| AMD Radeon on Windows | DirectML (`torch-directml`, in its own `venv-directml`) | TrackMask, text find, the matte refiners, CorridorKey |
| AMD Radeon on Linux | ROCm 6.4 | everything but gsplat's fast splat kernels (CUDA only) |
| none of these | the CPU build | everything, slowly |

* The ML section shows what the worker found, for example *running on Intel(R)
  Arc(TM) B580 Graphics via Intel XPU*, or *AI masking on AMD Radeon RX 7900 XTX via
  DirectML; other ML nodes on the CPU*.
* When a backend can't run part of a model (DirectML lacks some of PyTorch's
  operators), or runs out of memory, the job carries on on the CPU and its log says so.
* To pick a GPU yourself, run `bin\ml\setup-ml.bat "<ml home>" amd` (or `nvidia`,
  `intel`, `cpu`), or set `WELDER_ML_GPU` before **Set up ML**. Running setup again
  after a GPU change swaps the PyTorch builds in place.
* `WELDER_ML_DEVICE` makes the worker use one backend (`cuda`, `rocm`, `xpu`,
  `directml`, `cpu`), and `WELDER_ML_DEVICE_INDEX` picks among several GPUs. Stop
  the worker in the ML section after changing them.
* DirectML runs on PyTorch 2.4.1 (the newest `torch-directml` supports), with
  full-precision maths, so it's slower than CUDA on a comparable card. TrackMask
  loads SAM 2.1 for every job there instead of keeping it loaded between jobs.

### Choosing where models are kept

**Edit > Preferences > ML models** manages every model in one place (**Manage
models...** in a node's ML section opens it):

* **Models folder**: where **Download** puts models and where Welder looks first,
  for example `D:\ML\Models`. Each model gets a folder of its own there
  (`D:\ML\Models\ltx-2.5`). **Default** goes back to `ml\models` in the ML home.
* When you choose a folder, Welder looks through it for models that are already
  there, also when they're laid out another way: folders named after the Hugging Face
  repository, Hugging Face's own cache folders, or loose weight files in `loras\`,
  `diffusion_models\`, `vae\` and so on. It uses them from where they are. **Find
  models in this folder** looks again after you've copied something in.
* Models in Welder's old folders keep working. **Move installed models here** takes
  them to the new folder: each is copied, checked, and only then deleted from the old
  place (on the same drive it's a rename).
* **Models**: every model by the node that uses it, with its state, **Download**,
  **install by hand** and its folder. **Folder...** gives one model a folder of its
  own, say a second drive for the biggest one; **Reset** puts it back on the models
  folder. If the folder you pick already holds other files, Download makes a folder
  for the model inside it.
* **Other folders with models** are looked in too, but nothing is downloaded to them.
* **ImageGen checkpoints and LoRAs**: the folders its menus list. Until you add one,
  those are `checkpoints\`, `diffusion_models\`, `unet\` and `loras\` in the models
  folder, and the Welder folder's `models\checkpoints` and `models\loras`.

The choice is saved in `<ml home>\model_paths.json`, so every Welder that shares the
ML home uses it. The Python environments and small caches stay in the ML home,
which is **ML folder** at the top of the same page. Pick another folder there and
run **Set up ML** in it (or copy the old folder over first); the models folder, the
Hugging Face token and offline mode come along. `WELDER_ML_HOME` does the same for a
whole machine, and wins: while it's set, the page shows its folder and can't change it.

### Installing models by hand

Instead of **Download**, you can put the models in the Welder folder yourself:

```
welder-0.1.0-win64\
  models\                     AI models installed by hand
    README.txt                what goes where, with sizes
    ltx-2.5\                  LTX-2.5: the transformer, Gemma text encoder, VAEs, upscaler
    ltx-ic-alpha-gen\         one folder per IC-LoRA (ltx-ic-upscaler, ltx-ic-relight, ...)
    mapanything\              whole repository
    dwpose\                    yolox_l.onnx and dw-ll_ucoco_384.onnx (Union Control pose)
```

Each folder has a `PUT_FILES_HERE.txt` with the Hugging Face page and the exact
file names. Download them in the browser (the page's *Files and versions* tab)
or with `hf download`. Subfolders don't matter: Welder finds each file by name,
up to three folders down. For MapAnything and Depth Anything, put the whole
repository in the folder (the one with `config.json`; one level down is fine).
The panel shows **ready** as soon as every file is there; hover it to see
which folder it found. **install by hand** next to **Download** makes the
folder and opens it.

With a models folder set in Preferences > ML models, **install by hand** makes the
folder there instead.

Models are looked for in this order: the model's own folder, the models folder
(both set in Preferences > ML models), `ml\models`, the Welder folder's `models\`,
the other folders listed in Preferences, then any folders in `WELDER_ML_MODELS`
(separated by `;`). When you update Welder, unzip the new version over the old
folder so `models\` stays put, or keep the models in a models folder outside it.

A few of TrackMask's edge refiners (ViTMatte, MEMatte) say **by hand** instead of
**Download**: the terms their weights may be used under aren't clear, so Welder doesn't
fetch them itself. **page** opens where they are published. They're optional. MEMatte needs
two things in its folder: its code (Code > Download ZIP on its GitHub page) and a .pth
checkpoint (linked there; the copies on Hugging Face are only this part), and detectron2
in the ML environment. Its row says which of the two is missing.

### Rendering AI nodes on other machines

An AI node renders the result of the last job it ran; rendering a comp (the
`welder render` command, a farm) never starts a job. The results are in the cache
folder, under `ml-jobs`, and a saved comp remembers which one each node uses. For
other machines to find them:

1. Set the environment variable `WELDER_CACHE_DIR` to the same shared folder on the
   workstation and on every render machine, or give `welder render` `--cache-dir`.
   (The command line doesn't read the cache folder set in Preferences.)
2. Run the AI nodes on the workstation, then save the comp. Or run them on the farm
   too: see [Running a node's job on a render farm](#running-a-nodes-job-on-a-render-farm).
3. Render as usual: `welder render shot.weld -f 1-100`.

CorridorKey can save its key to a **key folder** instead, and TrackMask can bake to a
folder: those need no shared cache. Or put a Write after the AI node and read its
files back in.

### Hiding the AI tools

**Preferences > Node Graph > Hide AI tools** takes the AI nodes and RIFE out of the
menus, the toolbar, the node search and the suggestions, turns off their Run buttons
and stops the MCP server. Comps that already have such nodes open and render as before.

### Machines without internet access

Welder's AI nodes run without a network connection once the Python
environments and the models are in place. Set up one machine that has internet
access, then copy what it made to the others:

1. On the connected machine, run **Set up ML** and download (or install by hand)
   the models you need. Run each node you use once: a few models fetch a small
   extra file the first time (the DINOv2 code MapAnything builds on, the Qwen3
   tokenizer for single-file FLUX checkpoints). Those land in the ML home too.
2. Copy the ML home (`%LOCALAPPDATA%\Welder\ml`, or the folder set with
   `WELDER_ML_HOME`) to each offline machine, to the same place or another
   (pick it as the **ML folder** in Preferences > ML models, or set
   `WELDER_ML_HOME` there). Welder points the copied environments at the
   copy's own Python when it starts. The job cache isn't in the ML home, so it
   isn't copied. Leave out `hf_token` if you don't want your Hugging Face token
   on the other machines.
3. Copy the models too: they're in the ML home's `models\` (downloads) and the
   Welder folder's `models\` (installed by hand), or the models folder set in
   Preferences > ML models. A shared drive works as well: make it the models folder
   there, or point `WELDER_ML_MODELS` at it on every machine.
4. On each offline machine, tick **offline** in any AI node's ML section (or set
   `WELDER_ML_OFFLINE=1`). The worker then never goes to the network, so nothing
   waits on a connection timing out, and **Download** is turned off.

An ML home set up by an older Welder has its Python in your user profile
instead. Run **Set up ML** once more with this version before copying: it moves
the environments onto a Python inside the ML home and keeps their packages.

### The Gaussian splat environment

GaussianSplat needs nothing installed by hand. **Set up ML** also builds
`venv-splat` in the ML home (`%LOCALAPPDATA%\Welder\ml\venv-splat`): Python
3.10, PyTorch 2.4 for CUDA 12.4 and gsplat 1.5.3's prebuilt CUDA kernels. It's
separate because gsplat's prebuilt kernels only exist for that PyTorch. The
GaussianSplat panel shows whether it's there. If it isn't, training still runs
but with a much slower PyTorch rasteriser, and **Set up ML** adds it (finished
steps are kept). To run the setup by hand: `bin\ml\setup-ml.bat` (optionally
with the ML home folder as its argument). It needs a current NVIDIA driver; the
CUDA toolkit is not needed. The panel shows whether the environment actually
loads (the worker tries it when it starts).

If training stops with `[WinError 126] ... Error loading ...\torch\lib\fbgemm.dll
or one of its dependencies`: PyTorch 2.4.0's `fbgemm.dll` needs
`libomp140.x86_64.dll`, which Windows doesn't have. Welder now adds a copy of
PyTorch's own OpenMP runtime under that name in `venv-splat\...\torch\lib`
before loading PyTorch, and setup installs 2.4.1. Update Welder, click **stop**
in the ML section so the worker restarts with the new code, and train again;
or run **Set up ML** once more.

gsplat's kernels need `setuptools` in `venv-splat` (PyTorch's extension loader
imports it); without it the splat env line says `No module named 'setuptools'`
and training falls back to the slow rasteriser. **Set up ML** now installs it,
keeps environments that are already there (re-creating one replaced its
python.exe, which fails while the worker runs), and stops the worker first.

The panel's splat env line also runs gsplat's kernels once (as training does
first). If gsplat loads but its kernels fail, the line turns yellow with the
error, and training uses the PyTorch rasteriser; the job log says so at the
start. That rasteriser keeps only each 16 px tile's result for the backward
pass (the rest is recomputed), so it no longer runs out of memory on full
plates. If it still does, the job retries at half the Max Size (down to
480 px) and says so. Out-of-memory errors are a single allocation that's too
big being refused, so a GPU monitor never shows the card filling up.

The worker starts on its own when a job is queued. The panel shows it as
running, with the GPU name and VRAM. **stop** ends it. When the last Welder
using it quits, the worker stops too (after the job it's on), so its models
don't stay in memory. A worker you started by hand keeps running.

## Hardware

These nodes are built for a 24 GB card such as an RTX 3090 or 4090.

* **LTX / AlphaGen** casts the transformer to fp8 and streams its weights from
  system RAM (**weights: cpu**), so it fits in about 5–10 GB of VRAM. You need
  roughly **64 GB of system RAM** for that. With less RAM, choose
  **weights: disk**: it's slower but uses little RAM.
  * Clips are processed in windows (**frames per pass**, 97 by default) that
    overlap and cross-fade, at up to **max size** (1280 px on the long side).
    The result is scaled back to the plate size.
  * Lightricks quote H100-class GPUs for Alpha Gen at full HD and 145 frames.
    On 24 GB, stay around 1280 px and under 100 frames per pass.
* **GaussianSplat** handles a few million splats on 24 GB.
  * **max size** sets the training resolution.
  * **every nth frame** skips frames on long shots.
* **NeRF** is pure PyTorch, with no compiled extensions. **rays per step**
  trades speed against memory.
* **Reconstruct** handles up to about 150 frames at once on 24 GB (**max frames**
  spreads them over the shot).
* **Depth** runs 32-frame windows, so shot length doesn't change the GPU memory it
  needs (Small: a few GB; Large: under 24 GB at the default **detail**, 518). The
  frames are held in system RAM at **max size**.

Without CUDA, everything still runs on the CPU, but only small tests are practical.

### Smaller cards (12–16 GB)

Most nodes also run on 12–16 GB cards such as an RTX 4070 or 4080, with
smaller settings. Where a node runs out of memory, turn down:

* **LTX / AlphaGen:** keep **weights: cpu** (or **disk**) and fp8; lower
  **max size** (960 px on the long side, say) and **frames per pass**. The
  64 GB of system RAM for **weights: cpu** still applies.
* **ImageGen:** **offload: auto** moves one component onto the GPU at a time
  when they don't all fit. FLUX 3 [klein] in fp8 suits these cards best.
* **Depth:** Small, or Large at a lower **detail**.
* **CorridorKey:** turn on **low VRAM**, or set **max size**.
* **TrackMask:** sizes itself to the GPU's free memory.
* **Reconstruct:** fewer **max frames**. **GaussianSplat:** a lower **max size**.
  **NeRF:** fewer **rays per step**.

To try settings for a smaller card on a bigger one, set `WELDER_ML_VRAM_GB`
(for example `12`) before starting Welder. The worker then won't use more than
that much GPU memory, and the ML section shows the limit.

## How a job runs

**Run** renders the node's inputs over its frame range, writes them to
`<cache folder>\ml-jobs\<key>\in` (the cache folder is set in Preferences; jobs
from older versions stay in `ml\jobs`) (float16 `.npy` frames, top row first) and queues the job.
The key is a hash of everything the job depends on: the task, the settings,
every input frame and the cameras. Running a node again with nothing changed
reuses the finished result instantly. Change anything and it runs again. Old
results stay in `ml\jobs` until you delete them.

Welder and the worker talk only through files in the ML home, so you can also
start the worker yourself, for example on another machine sharing the folder:

```
<ml home>\venv\Scripts\python.exe <strata>\bin\ml\strata_ml_worker.py --home <ml home>
```

Set `WELDER_ML_HOME` to use another folder, whatever **ML folder** in Preferences
says. `WELDER_ML_PYTHON` and
`WELDER_ML_SPLAT_PYTHON` point Welder at other Python environments.
`WELDER_ML_MODELS` adds folders with models. `WELDER_ML_OFFLINE=1` turns on
offline mode and `WELDER_ML_VRAM_GB` limits the GPU memory the worker uses. A
worker started by hand reads the model folders Welder uses from
`<ml home>\model_dirs.json`, and offline mode from the ML home.

## Running a node's job on a render farm

`welder run` does what a node's **Run** button does (**Key** on CorridorKey,
**Track** on TrackMask), with no editor open. Any farm manager that can start a
command can use it:

```
welder run \\server\project\shot01.weld CorridorKey1 --cache-dir \\server\welder-cache
```

It renders the node's inputs, runs the job on that machine's GPU, and saves in the
comp file which result the node now shows. It's one job for the node's whole
range (its **range** knob), so send it to one machine with a big enough card.
After it, `welder render` with the same cache folder works on any machine, with no
GPU or ML setup there. The nodes with a job are CorridorKey, AlphaGen, TrackMask,
ImageGen, GeoGen, LTX, Reconstruct, GaussianSplat, NeRF and Depth.

TrackMask's **Refine edges** runs by itself after Track when **mask output** is ViTMatte,
MEMatte or SAM High-Res, and that model is installed on the machine (if it isn't, the
command says so). The smooth mask outputs need no job. `--job refine` runs only the
refining, on tracks that are already there.

**What each machine needs**

* A cache folder they all reach: that's where results are. Give `--cache-dir <folder>`,
  or set `WELDER_CACHE_DIR`. Without either, the cache folder picked in Preferences is
  used. `welder render` takes `--cache-dir` too.
* The comp remembers the cache folder a result was written to. A Welder with a cache
  folder of its own (the artist's, on a local disk) looks there too, so the finished
  frames show without setting anything.
* To run jobs: the ML setup and the node's models. The ML folder picked in Preferences
  is used. A farm service often runs as another user, who has other preferences and
  another default ML home: give `--ml-home <folder>`, or set `WELDER_ML_HOME`.
* Room on a local disk, when the cache folder is on the network: the input frames and
  CorridorKey's working files (tens of GB for a long 4K clip) go to the temporary
  folder, and only the finished frames go over the network. `WELDER_ML_SCRATCH` names
  another folder for them. Without enough room they go in the cache folder.
* Write access to the comp's folder, to save the result in the comp (or `--no-save`).

**Options**

| | |
|---|---|
| `-f 12` | The frame, for nodes that work on a single one (ImageGen, GeoGen) and TrackMask's forward / backward. The comp's first frame if left out. |
| `--job <name>` | One job of a node that has several: TrackMask `main`, `refine`, `find`, `preview`; NeRF `main`, `render`. Without it the first runs, and TrackMask's **Refine edges** after it when Mask Output uses a refiner. |
| `--no-save` | Leave the comp file alone. |
| `-v` | The worker's whole log, instead of the progress alone. |
| `--no-gpu`, `-t`, `--cache-mb` | For rendering the inputs, as in `welder render`. |

It ends with 0 when the result is there, 1 when something failed (the reason and the
end of the worker's log are printed) and 2 for a wrong command line. Progress is
printed as lines that start with a percentage.

**Good to know**

* The job runs from the comp as it's saved. Edits saved while it runs are kept: only
  that node's result is added. But a comp still open in Welder doesn't have the
  result, and saving it writes over the file. Open the comp again first, or press
  **Run** on the node: with the same settings and cache folder it picks up the
  finished result at once.
* An AI node above another needs its result first. Run them one after the other.
* Started twice, a finished job isn't run again. If another machine is on the same
  job, the second waits for it. A job whose machine died is taken over, after 25
  seconds without a sign of life.
* If the farm manager ends `welder`, its worker stops too.
* ImageGen's seed isn't moved on, so running the same comp again makes the same picture.
* If results should be readable without the shared cache, set CorridorKey's **key
  folder**: it's written before the command ends.

## The nodes

### AlphaGen
* **Input:** src. **Output:** src with the matte in alpha, premultiplied
  unless **premultiply** is off. **invert** flips the matte.
* The model decides what the foreground is: there's no prompt or mask.
* Frames outside the range it ran on pass through unchanged.

### LTX
* **Inputs:** src (the reference clip; called **layout** on Layout to Render),
  mask (Inpaint only) and style (optional, any preset).
* **style** is an image that becomes the first frame: the look the shot starts
  from. Welder uses the style input's frame at the start of the range, so a
  Read of a single still works. **style strength** sets how closely frame 1
  follows it. Make the frame with ImageGen, or paint it.
* **IC-LoRA** picks the preset. The panel shows the preset's notes, and
  **use the prompt template** fills the prompt with the wording the LoRA was
  trained on. Replace the `<...>` parts.
* **reference** sets what the model sees:
  * `preset`: what the preset expects.
  * `input`: src as is, for example a depth pass from SceneRender, or your
    own edges or pose.
  * `depth`: made with Video Depth Anything Small, which stays steady over
    time.
  * `canny`: edges. The Union edges preset defaults to Lightricks' 92 / 200.
  * `pose`: skeletons (body, hands, face) made with DWPose.
  * `inpaint`: the mask is painted #66FF00 into the reference.
  * `outpaint`: the same, for the new area: the mask input's alpha, or, with
    no mask, wherever src has no alpha.
  * `relight`: a shaded ball showing **light azimuth / elevation** is drawn
    top right.
* **stages:**
  * `preset` (the default): the preset's recipe. Layout to Render runs
    `two + IC-LoRA`, Outpaint `two + IC-LoRA`, the Union Control presets
    `two` (Lightricks' Union Control recipe). The others run `one`.
  * `one`: a single pass at native size. Lightricks recommend this for most
    IC-LoRAs because it holds identity better.
  * `two`: adds LTX's 2x latent upscale pass. Sizes snap to multiples of 64.
  * `two + IC-LoRA`: also keeps the reference and your LoRAs on the second
    pass.
* **chain windows** (on by default): on long shots, each window after the
  first starts from the frame the previous window made there, so the look
  carries through. The upscaler and Alpha Gen don't chain.
* **LoRA stack:** your own LTX-2.x LoRAs, picked from the same LoRAs folder
  that ImageGen uses. Each row has on/off, a file and a weight from -2 to 2.
  They run together with the preset's IC-LoRA, on the same passes. A style
  LoRA trained for LTX-2.x changes the look; an image-model LoRA (FLUX, SDXL)
  won't load.
* **Layout to Render** (LTX-2.5) turns a layout into a finished shot.
  * layout: a grey clay render, a playblast or a blocky previs from Blender
    or Unreal. It gives the camera path, motion and placement. A detailed
    clay render isn't needed.
  * style: a finished-looking first frame. Don't use the grey clay frame.
  * prompt: one or two sentences describing the finished shot, matching the
    style frame. Don't write "clay", "3D" or "Unreal".
  * 24 fps; 1920x1088 is a known good size (set **max size** to 1920).
* **Union Control** (depth, edges, pose or as is) follows src's structure.
  Describe the look, not the motion. Lower **LoRA strength** to 0.5-0.8 for
  a looser guide.
* **Clean Plate** removes people or objects. Describe the scene as it looks
  empty and name what to remove.
* **Outpaint** extends the frame. Put src on the bigger canvas first
  (Reformat or Crop with transparent padding), or connect a mask whose alpha
  marks the new area. Describe only what goes there.
* **Ingredients** keeps characters, props and a location consistent from a
  reference sheet: one image with a clean panel per element on black.
  Connect the sheet to src (a still is fine). The frame range sets the
  length; each pass is at least 121 frames. The prompt has two parts:
  `Reference sheet: …` and `Generated video: …`. It was trained at 768x448, so
  max size defaults to 768.
* **Instant Shave** removes beards. Keep `REMOVEBEARD` at the start of the
  prompt.
* **SDR to HDR** turns an SDR plate into scene-linear HDR (values above 1)
  with Lightricks' HDR pipeline. The whole range goes through in one pass,
  with no prompt. It needs its own copy of the LTX-2.5 video VAE (1.5 GB).
* **Union Control, Motion Control, Inpaint, Outpaint, Relight, Instant Shave
  and Pixel Upscaler x4** are LTX-2.3 adapters. Lightricks' own LTX-2.5
  workflows load these 2.3 adapters onto LTX-2.5 the same way.
* **Pixel Upscaler x2 / x4** output two or four times the input size. They
  invent plausible detail rather than recovering real detail. x4 works best
  from a small draft (around 280p).

### ImageGen
* **Models:** FLUX.2 [dev] and [klein], and FLUX 3 [klein]. Put a Diffusers
  folder in the checkpoints folder (FLUX 3: `black-forest-labs/flux-3-image-klein`
  or `flux-3-image-klein-base`, the whole repository; you accept BFL's terms on
  Hugging Face first). A transformer-only `.safetensors` runs on the matching
  folder (**base model: auto**): BFL's own FLUX 3 files, their fp8r / nvfp4
  versions and ComfyUI fp8 files all work.
* **FLUX 3 [klein]** is distilled: 4 to 16 **steps** and no guidance or
  negative prompt. **[klein] base** takes about 50 steps, **guidance** around
  3.5 and a negative prompt. Prompts can name the reference images as
  `<ref_image_0>`, `<ref_image_1>`, ... (the reference input first, then the
  source with **source as reference**).
* **prompt upsampler** (Advanced, FLUX 3 only, off by default) rewrites the
  prompt with BFL's 9B upsampler before generating. Put
  `black-forest-labs/flux-3-image-klein-pup` next to the FLUX 3 folder. It is
  loaded for the caption and freed again, so it never shares a 24 GB card with
  the image model; the caption is kept with each take.
* **Memory:** FLUX 3 [klein] is about 11 GB in bf16 (6 GB in fp8) plus an 8 GB
  text encoder, so **offload: auto** keeps one of them on a 24 GB card at a
  time. fp8r runs fast on RTX 40-series and newer; nvfp4 needs an RTX 50-series.

### GaussianSplat
* **Inputs:** src (the plate), cam, and mask (optional).
* **cam** is usually a solved CameraTracker; its 3D points seed the splats.
  With **cameras from: MapAnything**, the worker estimates the cameras
  itself, and no camera input is needed.
* **refine cameras** jointly optimises a pose correction for every frame
  while the splats train. One camera is held fixed as the reference.
  **refine focal** adds a shared focal correction.
* **mask:**
  * `exclude`: alpha marks pixels to ignore, such as people or moving cars.
  * `include`: only the masked area counts.
* **show:**
  * `source`: the plate.
  * `reconstruction`: the trained splats rendered from each training frame,
    to check the fit.
* **Using the result:**
  * Connect the node to **SplatRender**'s splat input, and any camera to its
    cam input.
  * As a camera, it provides the refined camera.
  * In the 3D viewer, the splat centres show as a coloured point cloud.

### Reconstruct
* **Input:** src.
* After **Reconstruct**, the node passes src through with `depth.Z`
  (1 / distance, like SceneRender's) and provides the estimated camera.
  Connect it to Plane3D, Project3D or SceneRender like any camera.
* The point cloud shows in the 3D viewer.
* **film back** sets the aperture used to turn the estimated focal length
  into millimetres.
* Scale and orientation:
  * The scene is in metres (MapAnything is metric).
  * The world is the first frame's camera, turned to +Y up.

### Depth
* **Input:** src. **Generate depth** runs the frame range; the node then passes src
  through with `depth.Z`.
* **depth: relative** gives the scene's shape without units: disparity (about 1 at the
  near end of each shot, falling towards 0 far away), which is already depth.Z's sense
  (bigger = nearer). That's all DepthMix needs (leave "it holds" at 1/z).
* **depth: metric (metres)** gives distance in metres, written as 1 / metres like
  SceneRender's depth.Z, so it can sit beside a tracked 3D scene. It's trained on
  driving and indoor scenes: treat the scale as approximate.
* **model:** small (fast, Apache 2.0), base, large (finer edges; weights
  **CC-BY-NC-4.0, non-commercial use only**: not for paid client work without a licence
  from ByteDance).
* **split at cuts** finds hard cuts and runs each shot on its own: the model carries
  its depth scale from window to window, which goes wrong across a cut.
* **detail** (518) is the model's working size; higher gives finer edges and costs
  time and memory. **max size** (1280) is how big the frames are sent; the depth is
  scaled back up to the plate.
* **view: depth (grey)** shows near as white and far as black, to check it.
* Unlike running the single-image Depth Anything frame by frame, the video model ties
  frames together, so an effect driven by this depth doesn't flicker.

### CorridorKey
* **Inputs:** src (the green or blue screen plate) and, optionally, **hint**: a rough
  matte, white = keep (a quick ScreenKeyer, a garbage roto, an AlphaGen). Without a hint,
  CorridorKey picks the subject itself. **Key** runs the frame range.
* **view: keyed** is CorridorKey's despilled foreground with its matte (premultiplied
  unless you turn **premultiply** off). **plate + matte** keeps your plate and only
  replaces the alpha, for when you want to despill your own way. **matte** shows the
  alpha in RGB.
* **despill** (0.5) is how much screen colour it takes out of the foreground.
* **use hint**: every frame (a hint per frame), first frame (only frame one steers it,
  then it carries its own matte forward), or none. **hint from**: the hint input's
  alpha or its luminance. **hint trust**: 0.95 for a good matte, 0.75 for a rough
  automatic one, 0.5 or less for a scribble.
* **frames at once** (0 = automatic): CorridorKey looks at this many frames together.
  More is steadier and takes more GPU memory. Automatic picks the most that fit the
  GPU's free memory: on a 24 GB card about 48 frames at 1080p and 8 at 4K. With a
  number set, **low VRAM** gives the same result with far less memory, slower.
* **max size** (0 = the plate's size) keys smaller frames, which is much quicker: half
  the size is a quarter of the pixels. The result is scaled back up. With **full size
  detail** the matte then follows the full size plate's edges and solid parts get the
  plate's own detail back, instead of a soft scale up. Worth trying on 4K and larger
  plates; compare a few frames with a full size key first.
* When it's done, the node (and `welder run`) says how long the plates, the keying and
  the saving took. It also says when its working files had to go over the network
  because this machine's disk had no room.
* Welder sends the plate as scene-linear (linear Rec.709) EXR frames and reads back
  scene-linear EXRs, so values above 1 survive. It doesn't convert log or wide-gamut
  plates for CorridorKey beyond that: linearise them first, as the working space does.
* **key folder** (for network rendering and handing comps between artists): the key
  lives in this machine's ML cache, which render nodes and other machines can't see.
  Pick a folder they can all reach (the **...** button; a mapped drive is stored as
  its `\\server\share` path) and each finished key is saved there by itself (**save
  when keyed**), or press **Save Key to Folder** for a key you already have: half-float
  EXRs (`key.#####.exr`, straight RGBA, linear) and a `manifest.json` naming the key
  they're from. A machine without the key in its cache reads it from the folder; one
  with neither (or a folder holding an older key) stops the render with an error
  instead of passing the unkeyed plate through. Use one folder per CorridorKey node.
* The plates CorridorKey reads are staged as uncompressed EXRs inside the job's folder
  in Welder's cache folder (Preferences), on the machine that runs the key, and
  deleted when it's done: a fast local disk there is quickest.
* **Needs:** a GPU: an NVIDIA RTX 30-series or newer (CUDA) works best; Intel Arc
  (XPU) and AMD Radeon (DirectML on Windows, ROCm on Linux) run it too (see
  [AMD and Intel GPUs](#amd-and-intel-gpus)). Away from CUDA it picks its temporal
  window from the card's memory instead of measuring free memory. And `venv-corridorkey`
  (the panel says **Update ML** when it's missing).
* **It isn't part of Welder.** Its licence can't be bundled with Welder's AGPL, so
  **Download** (about 5 GB) fetches CorridorKey's own code from Corridor Digital's
  GitHub (at the commit Welder was tested with) and runs its `download_weights.py`,
  which gets its weights and the C-RADIOv4, MoGe-2 and RVM models from their
  publishers, into `ml\models\corridorkey-2`. To install it by hand, see that
  folder's `PUT_FILES_HERE.txt`.

### AITracker
* **Input:** the plate. Open its properties and view it: **add point**, then click in the viewer
  where each point goes (or Ctrl+Alt+click). The track buttons (or Z / X / C / V) follow the
  selected points (all enabled ones when none are selected) from the current frame: to the end or
  start of the play range, one frame, both ways, or over a range you type.
* **Same controls as Tracker and PlanarTracker:** the table, the track row, the reference frame
  (set to current frame, go to) and the keys row are in the same place on all three. **Export**
  makes the same nodes as the Tracker's: FourPoint (four points), Transform (stabilize,
  match-move, remove or add jitter) and ReferenceLink. Frames where a point is hidden are left
  out of the exports. A knob can also read a point: `AITracker1.point_1.x`.
* **Runs inside Welder**, not in the ML worker: TAPNext++ (Google DeepMind's online point
  tracker) through ONNX Runtime's native library, frame by frame on a background thread.
  On the GPU with CUDA (NVIDIA), else on the CPU (much slower: seconds a frame at 256).
  Each frame goes through the comp's viewer display transform (OCIO) first, as the model
  expects display-referred pixels. The results are keyed on `x`, `y` and `vis` of every
  frame as one undo step; Esc cancels and keeps what's done.
* **Install:** **Download** TAPNext++ 256 (Quality Fast 256) or 512 (High 512) in the ML
  panel. Google ships the model as a PyTorch checkpoint only (about 2.5 GB), so the worker
  downloads it, converts it to ONNX (`tapnextpp_256.onnx`, about 1 GB; a few minutes and
  several GB of memory), checks the conversion against PyTorch and deletes the checkpoint.
  It also fetches ONNX Runtime 1.32 (the CUDA build when the worker's PyTorch has CUDA)
  into `<ML home>/onnxruntime/lib`. CUDA's own libraries (cuDNN, cuBLAS) come from the
  worker's PyTorch. By hand: see `PUT_FILES_HERE.txt` in the model's folder.
* **Neural Refine** (on by default): each point's patch from the seed frame is matched on the
  full-resolution plate (normalized cross-correlation, with a quadratic fit for the sub-pixel
  part), round where the point's own motion puts it and round the model's estimate, in a window
  of about 1.5 model pixels each way. That takes out the jitter of the model's 256 / 512 grid,
  where a small feature on a 4K plate is less than a pixel. The patch's size is chosen per point
  on the seed frame: the smallest one that looks like nothing else nearby, so a button on a
  strap is matched as the button, and a soft picture gets a big patch. A smaller one is tried
  when that one doesn't match (the feature sits on an edge, or what's behind it changes), and
  the patch turns and scales with the feature. When the feature no longer looks like the seed
  frame, it is followed from its last match, until the seed's patch matches again. Without any
  match the point keeps the model's estimate, corrected by how far off the model was at the last
  match, so it doesn't jump. Not a second network: TAPNext++ has none.
* **Track Scale:** 4 more points in a tight square round each point (2.5% of the frame's long
  side) are tracked with it, and a similarity (rotation, scale) is solved from them each frame:
  keyed as the point's `rotate` / `scale`.
* **Smooth:** when a track ends, a Gaussian-weighted local quadratic fit (Savitzky-Golay's idea)
  over the keys it made, up to 6 frames each way at 1; the seed frame's keys stay.
* **Transform tab:** None passes the plate through untouched. MatchMove / Stabilize warp it through
  the Transform node's code (GPU with the CPU fallback, its filters and motion blur) from the
  reference frame: a Track Scale point's own motion; else 2+ points' similarity; else one
  point's translation. A ReferenceLink can follow an AITracker too.
* **Cuts:** with **Detect Cuts** on, each frame the model sees is shrunk to a 32 x 32 grey
  thumbnail and compared with the last one: the geometric mean of the mean pixel difference
  (x4, capped at 1) and the histogram difference (16 bins). A camera move changes pixels but
  hardly the histogram, so it stays low; a hard cut changes both. At or over **threshold**
  (0.35) the frame is a cut; the cuts are listed when tracking ends.
* **AI Target / AI Guide:** type what to follow ("her nose", "the left shoe"). Florence-2
  base (Microsoft's vision-language model, ONNX export) runs its phrase-grounding task on the
  frame (stretched to 768 x 768, as its own processor does) and gives a box; its centre is the
  point. **Re-center at Cuts** starts from the points as placed and finds the target again
  on each cut frame; **Find Start + Cuts** also finds it on the frame you track from (a point
  named after the target is made when there is none). At a cut the tracker's memory is
  cleared and it starts afresh from the found point (with Neural Refine's patch taken again
  there); other points are keyed hidden after it. Not found at a cut: the point is keyed
  hidden until a later cut finds it; not found on the start frame: tracking stops and says so.
  The guide steers the first point tracked.
* **Auto-Detect Subjects:** RT-DETR R18 (COCO's 80 classes) on the current frame adds a point
  on the centre of each subject it finds, named by class ("person 1", "cup 1"), surest
  first: **classes** (comma separated, empty: any), **min score**, **max points**. Then track
  them as usual.
* **Memory:** Florence-2 (about 1.1 GB) and RT-DETR (about 80 MB) are never kept loaded while
  TAPNext++ runs through the frames: each is opened for the one frame that needs it (the start
  frame, a cut, Auto-Detect's frame), run, and its sessions closed (on CUDA, their VRAM is
  freed) before tracking carries on.
* **Install:** **Download** Florence-2 base (`florence2-base-ft`, from
  `onnx-community/Florence-2-base-ft`) and RT-DETR R18 (`rtdetr-r18`, from
  `onnx-community/rtdetr_r18vd`) in the ML panel; they fetch ONNX Runtime too when it isn't
  there yet.
* **Overrides:** `WELDER_ONNXRUNTIME` (ONNX Runtime's folder), `WELDER_TAPNEXT_DIR` (a
  folder with the `.onnx` files), `WELDER_FLORENCE_DIR` / `WELDER_RTDETR_DIR` (the two models'
  folders), `WELDER_ONNX_DEVICE` (`cpu` / `cuda`).

### TrackMask
* **Inputs:** src, and an optional mask (an object can take its mask from it on a frame). Open its
  properties and view it: the viewer's tools are on.
* **Objects:** up to 16, listed in the panel. Clicks go to the active one (click a row to pick
  it, double-click to rename; **New object** / **Delete object**). Objects can be made, and
  clicked on, on any frame.
  * **click** a point on the object; **Shift+click** a point that isn't it (a background
    bit it grabbed); **drag** a box round the object; **Ctrl+click** removes a point (off
    the points: the box). Clicks belong to the frame they're made on (an anchor).
  * Each change runs a quick one-frame preview (the model stays loaded on the worker, so
    after the first one it's quick). **M** in the viewer shows the matte in red.
* **Track** follows every object through the frame range: backwards from its first anchor,
  between anchors (with both as SAM's conditioning frames), and forwards from its last.
  **track** both / forward / backward runs only the frames on that side of the current one.
  Frames already tracked from the current anchors are skipped, so after an edit only the
  frames between that object's neighbouring anchors run again.
* **Set keyframe** (a correction keyframe): keeps the active object's matte on this frame
  exactly as it shows now, and the track holds to it from both sides. **< key** / **key >**
  jump between the active object's keyframes. Clicking on a keyframe's frame replaces the
  kept matte with the new clicks.
* **Object manager** (floating over the viewer; drag its header to move it). Per object:
  the eye (shown at all), the diamond (a visibility key on this frame: off / on from here on),
  its name (click: the active object; double-click: rename), **R G B A** (the output channels
  it goes into; alpha by default), **< o >** (previous keyframe, set / remove a correction
  keyframe here, next keyframe), the square (hide its points and boxes), **x** (delete). **+**
  adds an object.
* **Mask input:** besides giving objects their masks, its **Main** (alpha), **R**, **G** and
  **B** channels can each be blended onto the matte with its own operator (Off, Add,
  Subtract, Intersect, Multiply), always in the order Main, R, G, B. On the GPU for large
  frames.
* **Text:** type what to look for in **find** ("person, dog") and press **Find text objects**:
  OWLv2 (Google, Apache 2.0) boxes each one on the current frame and each box becomes an
  object. **Re-find Text Objects** looks for them again every few frames while tracking and
  picks up an object again where its track lost it, matched by position and look.
* **model:** large (best), base_plus, small, tiny (quickest) - all SAM 2.1, Apache 2.0.
* **leak cleanup** (default 2): SAM's mask is the 0 crossing of its logits. Parts of an object
  where it was never at least this sure (its faint leaks into the background) are dropped, as
  are specks. 0 keeps everything. Changing it tracks again.
* **Edges at full size.** SAM always makes a 256 x 256 mask of the frame (it sees a 1024 x 1024
  picture), so on a 4.6K plate one step of its mask is ~18 x 12 plate px. TrackMask keeps its
  logits and cuts them at the plate's own size, with an antialiased edge **edge width** px wide.
  The edge is sharp, and the matte is solid 1 inside however sure the model was. Tracks made
  before this show their soft matte, as RAW does.
* **mask output:** how the tracked matte is shown.
  * **RAW Mask**: the model's matte as it comes (older saves keep this look).
  * **Hard Mask**: cut at a threshold.
  * **Guided Smooth Mask** (the default): smoothed along the plate's own edges with a guided
    filter (radius, edge detail). On the GPU for large frames.
  * **SAM High-Res**: after Track (or with **Refine edges**), SAM's image model segments the
    tracked edge again in tiles of **tile** plate px (1024: one mask step per 4 plate px), only
    along the edge, prompted with the tracked matte there. A tile's answer is used only within a
    few of the tracked mask's steps of its edge, faded in from the tile's sides. Where it disagrees
    with the track away from the edge (it lost the object in that tile), the tile is ignored. The
    result is then smoothed like Guided Smooth. It uses the weights TrackMask tracked with
    (nothing to install), with the GPU's memory checked (one tile at a time, then the CPU). It is
    slower than tracking: about 6-15 tiles a frame for a person filling a 4.6K plate.
  * **ViTMatte** / **MEMatte**: a matting model works out the edges. **Refine edges** (also
    started by itself after Track) crops each object's box plus **crop padding** %, makes a
    trimap (sure inside / the band between **trimap inside** and **trimap outside** px / sure
    outside) and runs the model on the crop, in overlapping tiles on big plates. Only frames
    tracked from the current anchors whose refined edge is out of date run. **Direct Refiner**
    refines the mask input's alpha instead (a roto or key from upstream).
  * The weights are installed by hand (no download button until their licences are
    confirmed): ViTMatte (hustvl, through transformers) in the Welder folder's
    models/vitmatte-small or vitmatte-base; MEMatte (its code, a .pth checkpoint and
    detectron2) in models/mematte. Until they're there, or on frames not refined yet,
    Guided Smooth is shown and the panel says why.
* **matte:** binarize (threshold), grow / shrink (px), edge offset (fractions of a px),
  softness (px), levels (black, white, gamma), **temporal smoothing** (blends each pixel with
  the same pixel up to 4 frames either side, weighted by how far and how different, so edge
  flicker settles and real motion is kept), invert; **output** alpha (the plate with the
  matte in alpha, optionally premultiplied) or matte (white on black). The viewer shows the alpha
  channel, and TrackMask's matte output, without the view transform (a matte is data: under
  an ACES view, 1.0 would otherwise look ~0.75 grey). Grow, edge offset
  and the guided filter run on the GPU for large frames, with the CPU as the fallback.
* **Convert to Splines** turns the tracked mattes into animated Bezier shapes. Each object's outlines
  are traced (holes come out as shapes blended minus), corners are kept as cusp points, and the
  handles are fitted to the outline. Every key of a shape has the same number of points starting
  at the same place, so the shape doesn't swim between keys.
  * **convert:** the active object or all objects.
  * **key every:** a key every N frames, plus one on the last frame.
  * **points:** the count per shape (0: as many as the shape's most detailed frame needs).
  * **tolerance** and **corner angle:** how closely the shapes follow the matte, and how sharp a
    turn must be to count as a corner.
  * **to:** a new PowerRoto (the default) or Roto node next to TrackMask and fed by its src, or
    the clipboard.
  * **motion blur samples** and **shutter angle:** set the roto node's motion blur (shutter =
    angle / 360 frames).
* **Bake Masks to Disk** writes each frame's finished matte to the **bake folder** as a half-float
  EXR in the background, like a render. The EXR holds Y (the matte as grey) and A, plus R / G / B
  for objects routed there. A manifest keeps the hash each frame was made from: its anchors either
  side (per object), its refined edge, the settings and the inputs. Baking again only writes the
  frames whose hash changed, so after a correction keyframe only the frames between its
  neighbouring anchors bake again. With **use baked frames** on, frames show from the bake when
  their hash still matches. A damaged file or manifest is ignored: that frame is worked out and
  baked again.
* **GPU memory:** the worker keeps SAM's image features in a capped cache (a quarter of the free
  GPU memory, 256 MB to 2 GB). When the GPU runs out of memory, Track runs again with a small cache
  and then on the CPU. Refine edges first moves to smaller tiles (down to 256 px), then to the CPU.
  Either way the job finishes slower rather than failing.
* The panel says when the clicks have changed since the last Track.

### NeRF
* **Inputs:** src, cam, mask, and render cam.
* **Train** fits an Instant-NGP-style hash-grid NeRF with mip-NeRF 360
  contraction. Unbounded shots are fine.
* With **refine cameras**, it applies BARF's coarse-to-fine schedule: finer
  detail fades in over the first **coarse to fine** fraction of training,
  while the cameras are corrected.
* **Render** renders RGBA and depth.Z through render cam. Without one, it
  uses the refined training camera.
* **show:** `render`, `reconstruction` or `source`.

### SplatRender
* **Inputs:** bg, splat (a ReadSplat, a GaussianSplat, or a Scene of them),
  and cam.
* **splat colours:** `sRGB` (the default, for splats trained on video:
  converted to linear) or `linear`.
* **antialiased** applies mip-splatting's opacity compensation.
* **depth.Z output** is 1 / expected depth.
* It renders on the CPU, and its output matches the trainer's rasteriser.

## Licences

| Model | Licence |
|---|---|
| FLUX 3 [klein] and [klein] base, its prompt upsampler | FLUX Kommunity License: free commercial use of outputs for companies under $5M annual revenue (with content filtering or review of outputs); larger companies need a licence from BFL. The Qwen3-VL text encoder is Apache 2.0 |
| LTX-2.5 and its IC-LoRAs | LTX-2 Community License: free for entities under $10M annual revenue; larger companies need a commercial licence from Lightricks |
| MapAnything (`facebook/map-anything-apache`) | Apache 2.0 |
| Depth Anything V2 Small | Apache 2.0 |
| Video Depth Anything Small, Metric Video Depth Anything Small | Apache 2.0 |
| Video Depth Anything Base / Large (relative and metric) | CC-BY-NC-4.0: non-commercial use only |
| Video Depth Anything code (bundled in `ml/strata_ml/vendor`) | Apache 2.0 |
| SAM 2.1 checkpoints (`facebook/sam2.1-hiera-*`) and code (bundled in `ml/strata_ml/vendor/sam2pkg`) | Apache 2.0 |
| gsplat | Apache 2.0 |
| TAPNext++ (code bundled in `ml/strata_ml/vendor/tapnext`, checkpoints from Google) | Apache 2.0 |
| Florence-2 base (`onnx-community/Florence-2-base-ft`, Microsoft's weights) | MIT |
| RT-DETR R18 (`onnx-community/rtdetr_r18vd`, from `PekingU/rtdetr_r18vd`) | Apache 2.0 |
| ONNX Runtime (downloaded from its GitHub releases) | MIT |
| CorridorKey 2.0 (code and weights, `nikopueringer/CorridorKey2.0`) | Corridor Key Licence 2.0 (CC BY-NC-SA 4.0 plus additional terms): free to use for any lawful purpose including commercial projects, and what you make with it is yours. You may not resell or repackage it, or sell inference with it as a paid API; companies with more than US $20M annual revenue need a seat per user. Credit it as "CorridorKey". Its foundation models: C-RADIOv4-SO400M (NVIDIA Open Model License), MoGe-2 (MIT), RVM (CC-BY 4.0) |

Welder ships none of these weights (nor CorridorKey's code). They download from
Hugging Face (and GitHub, for CorridorKey) on your machine, under your acceptance of their terms.
