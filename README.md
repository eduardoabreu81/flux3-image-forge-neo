<p align="center">
  <img src=".github/banner.jpg" alt="FLUX 3 Image Klein for Forge Neo banner"/>
</p>

# 🖼️ FLUX 3 Image Klein for Forge Neo

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![reForge](https://img.shields.io/badge/reForge-Gradio_6-blue)](https://github.com/Panchovix/stable-diffusion-webui-reForge)
[![Gradio](https://img.shields.io/badge/Gradio-4.40_%7C_6-orange)](https://gradio.app/)
[![Version](https://img.shields.io/badge/Version-0.3.3-brightgreen)](https://github.com/eduardoabreu81/flux3-image-forge-neo)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) and [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)**

</div>

Generate with **[FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)** inside Forge Neo, using the checkpoint, preset and Generate button you already know - text-to-image, editing with up to 10 reference images, and layouts drawn with boxes in the prompt, even on 8 GB GPUs.

> [!Important]
> This extension requires an up-to-date **Forge Neo** (the `neo` branch). On an older version it stays disabled and tells you so in the console - Forge Neo itself keeps working as usual.

---

## 📋 Table of Contents

- [What's New](#-whats-new)
- [Features](#-features)
- [reForge](#-reforge)
- [Installation](#-installation)
- [Recommended Settings](#%EF%B8%8F-recommended-settings)
- [Tips](#-tips)
- [Credits](#-credits)

---

## 🆕 What's New

### v0.3.3 - Edits With Any Seed

- **Edits with the seed that made the picture come out right** - editing a picture with the seed and size that made it gave a harsher picture with dull, dirty colors: a red car asked to be yellow came out ochre. Any seed works now, on Forge Neo and on reForge. Edits with the same seed and settings as before come out different; text-to-image pictures stay the same, pixel for pixel
- **The second reference is no longer ignored** - with the seed that had made the first picture, an edit with two references could leave the second one out: asked for both cars on the road, it drew only the first

### v0.3.2 - Fast Edits On 8 GB Cards

- **Edits with a large reference no longer crawl on 8 GB cards** - on an RTX 2070, an img2img edit (or a large ImageStitch reference) took about 5 minutes, against 25 seconds for a picture with no reference: Forge Neo planned the memory for the picture alone, kept the whole model on the card and ran out of room for the reference. The reference is now counted, and the same edit takes under a minute (46 s of sampling at 1024x1024, 16 steps)
- Nothing changes for pictures without a reference

### v0.3.1 - Quiet On reForge

- **No "not verified" notice on reForge** - reForge lists the extension among its verified third-party scripts, so the "is not verified with third-party scripts" notice it writes on every generation of other families no longer names it
- **Forge Neo unchanged** - the same pictures as v0.3.0, pixel for pixel

### v0.3.0 - Runs On reForge

- **Runs on reForge** - the same install now also works on [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge) (Panchovix, Gradio 6), which loads FLUX 3 on ComfyUI's code; the extension adds only what reForge lacks and changes no reForge file
- **Reference images on reForge** - reForge's own field (up to three), each brought down to about one megapixel on the 16-pixel grid before the autoencoder
- **Layout by Boxes on reForge** - the JSON that sd-dynamic-prompts breaks is put back together before the prompt is encoded
- **Forge Neo unchanged** - everything works as in v0.2.0

Full version history: [Changelog](https://github.com/eduardoabreu81/flux3-image-forge-neo/wiki/Changelog) on the wiki.

---

## 🎯 Features

> [!Tip]
> Every example below, in full resolution and with its prompt and settings, is in the **[wiki](https://github.com/eduardoabreu81/flux3-image-forge-neo/wiki)**.

### 🖼️ Native Generation

<p align="center"><img src=".github/images/text-to-image.jpg" alt="A fox in the snow and a concrete church, with the distilled and the base model" width="720"></p>

- Runs inside txt2img and img2img - no separate tab, no extra environment
- Works with the Forge Neo model folders and the **VAE / Text Encoder** selector you already use
- Uses the same text encoder as Krea 2 and Iris 3B, and the same autoencoder as FLUX.2 - if you have them, you already have these files
- **Distilled** model: an image in 16 steps - about 25 seconds at 1024x1024 on an RTX 2070 with the INT8 file
- **Base** model: 50 steps with CFG, made for LoRA training and research
- Loads the light INT8 files for 8 GB GPUs, the full BF16 files, and NVFP4 for RTX 50 cards

### 🧩 Reference Images

<p align="center"><img src=".github/images/references.jpg" alt="A fox, the same fox with a red scarf, and the fox on a church pew under a poster, from three references" width="720"></p>

- **One picture:** add it in **ImageStitch Integrated** in txt2img, or use it as the img2img input - either way it becomes the reference, and the prompt describes the result
- **Several pictures:** add them in **ImageStitch Integrated**, in txt2img or img2img, up to 10, and refer to them in the prompt as "the first image", "the second image"...
- An edit with one reference takes about a minute on an RTX 2070; three references, about a minute and a half
- **Any seed works**, also the one that made the picture. With the same seed and size, an edit used to start from the very noise its picture grew from and came out harsh and dull. The extension now shuffles the noise of every edit; the same seed and pictures still give the same edit

<p align="center"><img src=".github/images/edit-any-seed.jpg" alt="Four friends in a red convertible on a coastal highway; the edit to a yellow car before, ochre and dull; and the same edit now, bright yellow" width="900"></p>
<p align="center"><sub>The prompt of the picture with "yellow" in the place of "red", and the seed that made the picture: the picture, the edit before version 0.3.3, and the edit now</sub></p>

### 📐 Layout by Boxes

<p align="center"><img src=".github/images/layout.jpg" alt="A running silhouette in a centered box, and a teapot and a vase placed in opposite corners" width="720"></p>

- Tell the model where each thing goes: add a list of boxes at the end of the prompt, in the format of [Black Forest Labs' guide](https://docs.bfl.ai/flux_3/flux3_image_bounding_boxes)
- Each box is `[top, left, bottom, right]` on a 0-1000 grid, with a short description, and the caption mentions it by its name, such as `<vase_1>`
- Works with **sd-dynamic-prompts** installed

### 🖱️ Draw the Boxes

<p align="center"><img src=".github/images/layout-panel.jpg" alt="The box panel with a teapot box and a vase box, and the picture made from them" width="720"></p>

- No need to type coordinates: install the companion **[Regional Boxes](https://github.com/eduardoabreu81/sd-regional-boxes-neo)** extension, drag on its frame to draw each box, and it writes the list into the prompt
- It also places, adds, moves and removes things for box edits, with the input picture behind the frame in img2img

### ✂️ Edit by Boxes

<p align="center"><img src=".github/images/box-edits.jpg" alt="A mug on a table; a cactus added in a box; the mug removed; the mug moved to the left" width="720"></p>

- With a reference image, add, remove, move or replace things by giving their boxes: where they are in the reference and where they should go
- A box with no destination removes the thing; the rest of the picture stays as it was

### 🔌 LoRA

- FLUX 3 LoRAs through Forge's usual `<lora:name:weight>` syntax, with the BF16 and INT8 files alike

### 🛡️ Safe by Design

- Changes no Forge Neo file - remove the extension and everything is as it was
- Checks your Forge Neo at startup and stays disabled if something it needs is missing
- Tells you which file is missing under **VAE / Text Encoder** instead of failing with a generic error
- Other models are not affected

---

## 🔁 reForge

The extension also runs on **[reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)** (Panchovix, Gradio 6), which loads FLUX 3 itself on ComfyUI's code. There the extension adds only what reForge lacks, without changing any reForge file:

- **Reference images** - reForge's own field (up to three), each brought down to about one megapixel on the 16-pixel grid before the autoencoder
- **Layout by Boxes** - the JSON that sd-dynamic-prompts breaks is put back together before the prompt is encoded

---

## 📦 Installation

1. Open Forge Neo or reForge
2. Go to **Extensions** → **Install from URL**
3. Paste: `https://github.com/eduardoabreu81/flux3-image-forge-neo`
4. Click **Install** and restart the WebUI
5. Accept the license on [black-forest-labs/flux-3-image-klein-comfy](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy) and place the files in the usual folders:

| Part | File | Folder |
| :--- | :--- | :--- |
| FLUX 3 checkpoint, distilled | `flux3-image-klein-int8-convrot` (8 GB GPUs), `flux3-image-klein-bf16` or `flux3-image-klein-nvfp4` (RTX 50) | `models/Stable-diffusion` |
| FLUX 3 checkpoint, base (optional) | `flux3-image-klein-base-int8-convrot`, `flux3-image-klein-base-bf16` or `flux3-image-klein-base-nvfp4` | `models/Stable-diffusion` |
| Qwen3-VL 4B text encoder | `qwen3vl_4b_int8_convrot` or `qwen3vl_4b_bf16` - Krea 2's `qwen3vl_4b_fp8_scaled` works too | `models/text_encoder` |
| FLUX.2 autoencoder | `flux2-vae` | `models/VAE` |

Files with `-base-` in the name are the base model; the others are the distilled model. Files downloaded under the old names keep working: among those, `_sd_` marks the distilled model.

6. Pick the **FLUX.3 Image** UI preset (**flux3** on an older Forge Neo), the checkpoint, and the text encoder and autoencoder under **VAE / Text Encoder**

---

## ⚙️ Recommended Settings

| Model | Sampler | Schedule type | Steps | CFG |
| :--- | :--- | :--- | :--- | :--- |
| **Distilled** | Euler | FLUX.3 | 16 | 1 |
| **Base** | Euler | FLUX.3 | 50 | 4 |

The **flux3** preset sets the distilled model's values. Leave the **negative prompt** empty, and use sides that are a multiple of 16. For edits with a reference, use **Denoising strength** 1.

---

## 💡 Tips

- Write full captions - framing, subject, background, lighting. Short prompts give generic pictures
- For edits, describe the whole picture you want with the change folded in - a short instruction such as "make it blue" can change the framing
- Use Euler and the FLUX.3 schedule with the distilled model; other samplers and schedules give worse pictures
- With **[Klein] Enable Reference** on, every img2img input also becomes a reference - turn it off for plain img2img variations
- A batch of different prompts fails in Forge Neo with this model, as with FLUX.2 Klein - generate them one at a time
- New text encoder files appear in the list after a restart of Forge Neo
- Before uninstalling, switch the UI preset to another one

---

## 📄 Credits

- **[Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)** by Haoming02
- **[FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein)** by Black Forest Labs - the model, its [reference code](https://github.com/black-forest-labs/flux-3-image-klein) and the mug photo of the box-edit examples
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** by comfyanonymous - the first implementation outside the reference code, and the INT8 files
- **[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)** by the Qwen team - the text encoder

The FLUX 3 Image Klein weights are released under the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/blob/main/LICENSE.md); this extension does not include them.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[Report Bug](https://github.com/eduardoabreu81/flux3-image-forge-neo/issues)** • **[Request Feature](https://github.com/eduardoabreu81/flux3-image-forge-neo/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
