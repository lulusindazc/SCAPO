# SCAPO: Self-Supervised Category-Level Articulated Pose Estimation from a Single 3D Observation

**CVPR 2026** · Can Zhang, Gim Hee Lee · National University of Singapore

[[Project page]](https://lulusindazc.github.io/SCAPOproject/)

## 1. Installation

Tested on Ubuntu with Python 3.7, PyTorch 1.11.0, CUDA 11.3 and PyTorch3D 0.7.8.

```bash
conda create -n scapo python=3.7 -y
conda activate scapo
conda install pytorch==1.11.0 torchvision==0.12.0 cudatoolkit=11.3 -c pytorch -y
conda install -c fvcore -c iopath -c conda-forge fvcore iopath -y
pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable"
pip install -r requirements.txt
cd vgtk && python setup.py build_ext --inplace && cd ..
```

## 2. Data

Download the datasets and put them in one folder:

* Real-world RGB-D dataset (basket, drawer, laptop, scissors, suitcase): [download](https://drive.google.com/file/d/1rfbVkHj8Uu0fmtuGDQGjUFi5oV86uWcb/view)
* Synthetic dataset, partial scans (laptop, safe): [download](https://drive.google.com/file/d/1xJw6K4RefEejBEth2i4wHyEPTYyBeWUJ/view?usp=sharing)
* Synthetic dataset, full scans (oven, washing machine, eyeglasses): [download](https://drive.google.com/file/d/1lHWyFI42EYLYnJPnCVMubKRaVwVvoU3x/view?usp=sharing)

```bash
ln -s /path/to/your/data dataset
```

```
dataset/
├── basket_output/  drawer_output/  laptop_output/  scissor_output/  suitcase_output/   # real world
├── pc/
│   ├── partial/{laptop_h, safe}/{train,test}/*.pt                                     # synthetic, partial scans
│   └── full/{oven, washing_machine}/{train,test}/*.pt                                 # synthetic, full scans
└── eyeglasses_split/pc/full/eyeglasses/{train,test}/*.pt                              # synthetic, full scans
```

**Eyeglasses.** Test object 9 in the original eyeglasses data has folded temples, so the full-scan archive contains a corrected split (`eyeglasses_split/`) with that object's test scans regenerated; the training set is unchanged. The scripts use this split by default.

## 3. Training and evaluation

Run one category on one GPU. Each script trains Stage 1 from scratch, then the rest of the pipeline, and evaluates the final checkpoint (epoch 200):

```bash
# synthetic: laptop_h | safe | oven | washing_machine | eyeglasses
CUDA_VISIBLE_DEVICES=0 bash scripts/run_synthetic.sh oven

# real world: basket_output | drawer_output | laptop_output | scissor_output | suitcase_output
CUDA_VISIBLE_DEVICES=0 bash scripts/run_real.sh scissor_output

# results table: the mean over each category's seed repeats
python scripts/compile_tables.py
```

* A script skips the steps it has already finished, so you can rerun it after an interruption.
* Each category is trained with 3 seeds (2 for real drawer and suitcase). To use several GPUs, start the script with `SEEDS=1` first. Once its self-training labels exist (`log/results/next_<category>_st.args` for synthetic, `log/s1reg/<category>_s2.pt` for real world), start `SEEDS=2` and `SEEDS=3` on other GPUs.
* Synthetic training uses no ground-truth pose or label. Real-world training uses the training scans' part and joint labels (the SJ setting of OP-Align).
* Outputs:
  * results: `log/results/x_<category>_<run>.result`
  * checkpoints: `log/<category>_x_<run>/`
  * per-scan test CSVs: `log/<category>_x_<run>*_test/`

## Citation

```bibtex
@InProceedings{Zhang_2026_CVPR,
    author    = {Zhang, Can and Lee, Gim Hee},
    title     = {SCAPO: Self-Supervised Category-Level Articulated Pose Estimation from a Single 3D Observation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {13802-13811}
}
```

## Acknowledgements

This code builds on [OP-Align](https://github.com/YC-Che/OP-Align), [E2PN](https://github.com/minghanz/E2PN), [EAP](https://github.com/Meowuu7/equi-articulated-pose), [Vector Neurons](https://github.com/FlyingGiraffe/vnn) and [BANMo](https://github.com/facebookresearch/banmo). See [LICENSE](LICENSE).
