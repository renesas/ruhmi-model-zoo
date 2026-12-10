## RUHMI Model Zoo

The first-party source code in this repository (SPDX `BSD-3-Clause` in the file headers) is
licensed under the BSD 3-Clause License below. Files that contain code derived from, or
vendor, third-party projects keep the upstream notices; their headers carry a combined SPDX
expression such as `BSD-3-Clause AND MIT`, and they are listed in
[Third-party notices](#third-party-notices) at the end of this file. Third-party models and
datasets are covered in [Third-Party Models and Data Licenses](#third-party-models-and-data-licenses).

### BSD 3-Clause License

Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Third-Party Models and Data Licenses

The repository source code is released under BSD-3-Clause (see above).
This repository does not distribute model weights, converted model files or dataset samples. `download_model.py` fetches the weights from the upstream sources below; datasets used for calibration or evaluation are supplied by the user. Third-party models and datasets remain under their original licenses.

| Use Case | Model License (upstream) | Datasets (user-provided, not included) |
|----------|--------------------------|----------------------------------------|
| MobileNetV1 (Image Classification) | Apache 2.0 (TensorFlow/Keras weights) | ImageNet-1k ([Terms of Access](https://image-net.org/download.php), non-commercial research/education) |
| MobileNetV2 (Image Classification) | Apache 2.0 (TensorFlow/Keras weights) | ImageNet-1k (as above) |
| MobileNetV3 (Image Classification) | Apache 2.0 (TensorFlow/Keras weights) | ImageNet-1k (as above) |
| ShuffleNetV2 (Image Classification) | BSD-3-Clause (torchvision weights) | ImageNet-1k (as above) |
| SqueezeNet 1.1 (Image Classification) | BSD-3-Clause (torchvision weights) | ImageNet-1k (as above) |
| MCUNet (Image Classification) | MIT (MIT HAN Lab) | ImageNet-1k (as above) |
| EfficientViT M0 & M2 (Image Classification) | MIT (microsoft/Cream EfficientViT) | ImageNet-1k (as above) |
| ResNet8 (Image Classification) | Apache 2.0 (MLCommons Tiny) | CIFAR-10 (dataset terms) |
| Visual Wake Words (Image Classification) | Apache 2.0 (MLCommons Tiny) | COCO 2014 (annotations CC BY 4.0; images under their individual Flickr terms) |
| YOLO-Fastest 1.1 (Object Detection) | YOLO LICENSE Version 2 (Darknet, public-domain style) | COCO 2017 (annotations CC BY 4.0; images under their individual Flickr terms) |
| YOLOX-Tiny (Object Detection) | Apache 2.0 (Megvii YOLOX) | COCO 2017 (as above) |
| NanoDet-Plus-m (Object Detection) | Apache 2.0 (RangiLyu/nanodet) | COCO 2017 (as above) |
| PoseNet MobileNetV1-0.5 (Pose Estimation) | Apache 2.0 (tensorflow/tfjs-models; rwightman/posenet-pytorch) | COCO 2017 keypoints (as above) |
| BlazeFace Front (Face Detection) | Apache 2.0 (Google MediaPipe); MIT (PINTO model zoo conversion) | WIDER FACE (CC BY-NC-ND 4.0) |
| MobileFaceNet (Face Recognition) | Apache 2.0 (foamliu/MobileFaceNet); MIT (timesler/facenet-pytorch MTCNN, calibration pre-processing). Weights were trained on MS-Celeb-1M (refined), a dataset withdrawn by Microsoft in 2019; review suitability before commercial use | LFW (research use) |
| MediaPipe Face Landmark (Facial Landmark) | Apache 2.0 (Google MediaPipe); MIT (patlevin/face-detection-tflite); MIT (ipazc/mtcnn, pre-stage) | Optional evaluation data, e.g. iBUG 300-W (dataset terms) |
| FastDepth (Depth Estimation) | MIT (dwofk/fast-depth via PINTO model zoo) | NYU Depth V2 (research use) |
| DeepLabV3 (Segmentation) | Apache 2.0 (TF Lite Task Library) | Pascal VOC 2012 (research use) |
| Keyword Spotting DS-CNN (Audio Classification) | Apache 2.0 (MLCommons Tiny) | Speech Commands v2 (CC BY 4.0) |
| YAMNet (Audio Classification) | Apache 2.0 (Google / TensorFlow models) | AudioSet (annotations CC BY 4.0; audio is YouTube content under its own terms) |
| RNNoise (Noise Suppression) | Apache 2.0 (Arm ML-zoo model); BSD-3-Clause (xiph/rnnoise DSP code in `embedded_c/`) | Edinburgh Noisy Speech Database (CC BY 4.0) |
| TinyWav2Letter (Speech Recognition) | Apache 2.0 (Arm ML-zoo) | LibriSpeech (CC BY 4.0); Fluent Speech Commands (academic, non-commercial only; its terms forbid commercial training, testing, benchmarking or product development) |
| Auto Encoder (Anomaly Detection) | Apache 2.0 (MLCommons Tiny) | DCASE 2020 Task 2 ToyCar (CC BY-NC-SA 4.0) |
| AD MicroNet Medium (Anomaly Detection) | Apache 2.0 (Arm ML-zoo) | DCASE 2020 Task 2 Slider (CC BY-NC-SA 4.0) |

> See [Third-party notices](#third-party-notices) for code derived from or vendored from these projects.
>
> Verify current upstream license terms before redistribution in your target product, geography, and commercial context.

## Third-party notices

Files listed below contain code derived from, or vendored from, the named upstream projects and are used under the upstream licences. Upstream notices are retained in the file headers. For Apache-2.0 entries, a copy of the licence is available at <https://www.apache.org/licenses/LICENSE-2.0>. The full MIT, BSD-3-Clause, ISC and MIT-CMU texts are reproduced once each [below](#licence-texts).

### xiph/rnnoise (kiss_fft, celt, opus code), rev. 1cbdbcf

- URL: https://github.com/xiph/rnnoise
- Licence: BSD-3-Clause
- Copyright: Copyright (c) 2007-2017, 2024 Jean-Marc Valin; Copyright (c) 2023 Amazon; Copyright (c) 2017, Mozilla; Copyright (c) 2005-2017, Xiph.Org Foundation; Copyright (c) 2003-2004, Mark Borgerding; Copyright (c) 2018 Gregor Richards; (c) 2007-2008 CSIRO; (c) 1994-2002 Xiph.Org Foundation (as in the individual file headers)
- Files:
  - `audio/noise_suppression/rnnoise/embedded_c/preprocessing.c`
  - `audio/noise_suppression/rnnoise/embedded_c/postprocessing.c`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/_kiss_fft_guts.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/arch.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/celt_lpc.c`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/celt_lpc.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/common.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/denoise.c`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/denoise_internal.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/kiss_fft.c`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/kiss_fft.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/opus_types.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/pitch.c`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/pitch.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/rnn_shim.h`
  - `audio/noise_suppression/rnnoise/embedded_c/rnnoise_dsp/rnnoise.h`

### ARM-software/ML-zoo

- URL: https://github.com/ARM-software/ML-zoo
- Licence: Apache-2.0
- Copyright: Copyright (c) 2021 Arm Limited
- Files:
  - `audio/noise_suppression/rnnoise/python/utils/rnnoise_preprocessing.py`
  - `audio/speech_recognition/tinywav2letter/python/inference.py`

### python-pillow/Pillow (Resample.c)

- URL: https://github.com/python-pillow/Pillow
- Licence: MIT-CMU
- Copyright: Copyright (c) 1997-2011 by Secret Labs AB; Copyright (c) 1995-2011 by Fredrik Lundh and contributors; Copyright (c) 2010 by Jeffrey 'Alex' Clark and contributors
- Files:
  - `vision/image_classification/mcunet/embedded_c/preprocessing.c`
  - `vision/image_classification/efficientvit/embedded_c/m0/preprocessing.c`
  - `vision/image_classification/efficientvit/embedded_c/m2/preprocessing.c`

### librosa

- URL: https://github.com/librosa/librosa
- Licence: ISC
- Copyright: Copyright (c) 2013--2026, librosa development team
- Files:
  - `audio/speech_recognition/tinywav2letter/embedded_c/mfcc_librosa.c`

### mit-han-lab/mcunet

- URL: https://github.com/mit-han-lab/mcunet
- Licence: MIT
- Copyright: Copyright (c) 2022 MIT HAN Lab
- Files:
  - `vision/image_classification/mcunet/python/download_model.py`
  - `retraining/vision/image_classification/mcunet/train.py`
  - `retraining/vision/image_classification/mcunet/tflite_conversion.py`

### patlevin/face-detection-tflite

- URL: https://github.com/patlevin/face-detection-tflite
- Licence: MIT
- Copyright: Copyright (c) 2021,2024 Patrick Levin
- Files:
  - `vision/facial_landmark/mediapipe/python/inference.py`

### DCASE 2020 Task 2 baseline (y-kawagu/dcase2020_task2_baseline)

- URL: https://github.com/y-kawagu/dcase2020_task2_baseline
- Licence: MIT
- Copyright: Copyright (c) 2020 Hitachi, Ltd.
- Files:
  - `real_time_analytics/anomaly_detection/auto_encoder/python/inference.py`

### microsoft/Cream (EfficientViT)

- URL: https://github.com/microsoft/Cream
- Licence: MIT
- Copyright: Copyright (c) Microsoft Corporation; Copyright (c) 2022 Microsoft
- Files:
  - `vision/image_classification/efficientvit/python/utils/efficientvit.py`
  - `vision/image_classification/efficientvit/python/utils/build.py`

### mlcommons/tiny

- URL: https://github.com/mlcommons/tiny
- Licence: Apache-2.0
- Copyright: Copyright (C) 2020 Hitachi, Ltd. (02_convert.py); keyword_spotting/keras_model.py carries no per-file copyright line
- Files:
  - `real_time_analytics/anomaly_detection/auto_encoder/python/download_model.py`
  - `retraining/audio/audio_classification/key_word_spotting/utils/model.py`

### tensorflow/models, research/audioset/yamnet

- URL: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
- Licence: Apache-2.0
- Copyright: Copyright 2019 The TensorFlow Authors
- Files:
  - `audio/audio_classification/yamnet/python/utils/features.py`
  - `audio/audio_classification/yamnet/python/utils/params.py`
  - `audio/audio_classification/yamnet/python/utils/yamnet.py`

### hollance/BlazeFace-PyTorch and google/mediapipe

- URL: https://github.com/hollance/BlazeFace-PyTorch ; https://github.com/google/mediapipe
- Licence: Apache-2.0
- Copyright: Copyright 2019 Matthijs Hollemans; Copyright The MediaPipe Authors
- Files:
  - `vision/face_detection/blazeface/embedded_c/postprocessing.c`
  - `vision/face_detection/blazeface/python/utils/blazeface_utils.py`

### rwightman/posenet-pytorch

- URL: https://github.com/rwightman/posenet-pytorch
- Licence: Apache-2.0
- Copyright: Copyright 2018 Ross Wightman
- Files:
  - `vision/pose_estimation/posenet/python/posenet/ (all files)`
  - `vision/pose_estimation/posenet/embedded_c/postprocessing.c`

### tensorflow/tfjs-models (PoseNet)

- URL: https://github.com/tensorflow/tfjs-models
- Licence: Apache-2.0
- Copyright: Copyright 2019 Google LLC
- Files:
  - `vision/pose_estimation/posenet/embedded_c/postprocessing.c`

### Megvii-BaseDetection/YOLOX

- URL: https://github.com/Megvii-BaseDetection/YOLOX
- Licence: Apache-2.0
- Copyright: Copyright (c) Megvii Inc.
- Files:
  - `vision/object_detection/yolox_tiny/python/utils/yolox_model.py`

### Licence texts

#### MIT License

Applies to the MIT entries above; the copyright line is the one given in the respective entry.

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

#### BSD 3-Clause License (xiph/rnnoise)

```text
Copyright (c) 2007-2017, 2024 Jean-Marc Valin
Copyright (c) 2023 Amazon
Copyright (c) 2017, Mozilla
Copyright (c) 2005-2017, Xiph.Org Foundation
Copyright (c) 2003-2004, Mark Borgerding

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

- Neither the name of the Xiph.Org Foundation nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

#### ISC License (librosa)

```text
Copyright (c) 2013--2026, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```

#### MIT-CMU License (Pillow)

```text
Copyright (c) 1997-2011 by Secret Labs AB
Copyright (c) 1995-2011 by Fredrik Lundh and contributors
Copyright (c) 2010 by Jeffrey 'Alex' Clark and contributors

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```
