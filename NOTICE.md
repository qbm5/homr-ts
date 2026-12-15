# homr-ts notices

homr-ts is an unofficial TypeScript / ONNX port of
[homr](https://github.com/liebharc/homr). It is not affiliated with or endorsed
by the homr project.

## Code licence

homr-ts is licensed under the GNU Affero General Public License, version 3
(`LICENSE`), with the homr app permission (`LICENSE_EXCEPTION.md`), an
additional permission under AGPL section 7.

- The code in `src/` is ported from the `homr/` directory of homr, which the
  homr copyright holders license under the AGPL with the homr app permission.
- The homr-ts contributors license their changes and additions in `src/` under
  the same terms: the AGPL with the homr app permission. For this purpose, read
  "the homr Library" in `LICENSE_EXCEPTION.md` as the code in `src/` and the
  worker built from it (`dist/homr-ts.worker.js`).
- Everything else in this repository (`scripts/`, `tools/`, `tests/`, build
  configuration) is licensed under the AGPL only.

Source code for every published version: https://github.com/qbm5/homr-ts
(each release is tagged `v<version>`; the version is in the first line of the
built worker and in `manifest.json`).

### If you use homr-ts in an app under another licence

The permission allows this when your app only calls the worker and contains no
part of it. You must:

1. keep the worker, including any changes you make to it, under the AGPL with
   the homr app permission, and provide its source;
2. show this in your app's legal notices, for example on an About or credits
   screen:

   > Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0

3. credit the model weights (next section) and keep the third-party notices
   below available to your users.

This summary adds no terms. `LICENSE` and `LICENSE_EXCEPTION.md` decide.

## Model weights

homr-ts does not contain model weights. It downloads homr's ONNX models
(`segnet.onnx`, `encoder.onnx`, `decoder.onnx`) from homr's GitHub release.
They are licensed under the Creative Commons Attribution-ShareAlike 4.0
International License (CC BY-SA 4.0),
https://creativecommons.org/licenses/by-sa/4.0/legalcode. See homr's
[LICENSE_WEIGHTS.md](https://github.com/liebharc/homr/blob/main/LICENSE_WEIGHTS.md).
Weights that homr first released under the AGPL-3.0 are also available under
CC BY-SA 4.0.

Credit them as:

> homr model weights by the homr contributors, https://github.com/liebharc/homr,
> licensed under CC BY-SA 4.0

`decoder_loop.onnx` is adapted from homr's `decoder.onnx` by
`tools/optimize_homr_decoder.py`: the unchanged decoder graph is wrapped in an
ONNX Loop, and initializers used only by an unused branch are dropped. It is
licensed under CC BY-SA 4.0. Credit it as:

> decoder_loop.onnx: homr model weights by the homr contributors,
> https://github.com/liebharc/homr, modified by homr-ts
> (https://github.com/qbm5/homr-ts), licensed under CC BY-SA 4.0

homr's [LICENSE_FAQ.md](https://github.com/liebharc/homr/blob/main/LICENSE_FAQ.md#model-weights)
lists the training datasets behind the weights and their licences. If you use
the weights commercially, check those yourself.

## Third-party code in the worker

The built worker contains code from, or ported from, the projects below. Each
keeps its own licence. The full texts are in `licenses/`.

| Project | Where | Licence | Text |
|---|---|---|---|
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) (`onnxruntime-web`, `onnxruntime-common`) | bundled into the worker unchanged | MIT | `licenses/onnxruntime-LICENSE.txt` |
| [OpenCV](https://github.com/opencv/opencv) 5.0.0 | ported to TypeScript in `src/detect/cv/` and `src/staff/cv*.ts` | Apache-2.0 | `licenses/opencv-LICENSE.txt`, `licenses/opencv-COPYRIGHT.txt` |
| [LAPACK](https://github.com/Reference-LAPACK/lapack) 3.9.0 (as bundled with OpenCV) | ported to TypeScript in `src/detect/cv/lapack.ts` | modified BSD | `licenses/lapack-LICENSE.txt` |
| [NumPy](https://github.com/numpy/numpy) | summation, statistics and sort routines reimplemented in `src/detect/np.ts` and `src/staff/numpyMath.ts` | BSD-3-Clause | `licenses/numpy-LICENSE.txt` |
| [Pillow](https://github.com/python-pillow/Pillow) | bicubic resize reimplemented in `src/pre/resize.ts` | MIT-CMU | `licenses/pillow-LICENSE.txt` |

The ported files are modified: they are TypeScript translations of the parts
homr uses, not the original sources. Each file's header names the source files
it was ported from.
