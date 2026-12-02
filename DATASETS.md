# Dataset Documentation & Sources

Authoritative reference for all datasets used in this project, for citation in the manuscript and for full reproducibility.

---

## 1. FER-2013

### Original source

- **Dataset:** Facial Expression Recognition 2013 (FER-2013)
- **Primary reference:** The facial expression recognition challenge was part of the *Challenges in Representation Learning* ICML 2013 Workshop, organized by Kaggle.
- **Official ICML Competition:** https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge
- **Dataset Mirror (Kaggle):** https://www.kaggle.com/datasets/deadskull7/fer2013
- **License:** Research-purposes. The official Kaggle competition page treats the dataset as open for academic/research use. Verify terms before commercial use.

### Canonical citation

> Ian J. Goodfellow, Dumitru Erhan, Pierre Luc Carrier, Aaron Courville, Mehdi Mirza, Ben Hamner, Will Cukierski, Yichuan Tang, David Thaler, Dong-Hyun Lee, Yingbo Zhou, Chetan Ramaiah, Fangxiang Feng, Ruifan Li, Xiaojie Wang, Dimitris Athanasakis, John Shawe-Taylor, Maxim Milakov, John Park, Radu Ionescu, Marius Popescu, Cristian Grozea, James Bergstra, Jingjing Xie, Lukasz Romaszko, Bing Xu, Zhang Chuang, and Yoshua Bengio. **Challenges in Representation Learning: A Report on Three Machine Learning Contests.** In *ICML 2013 Workshop on Challenges in Representation Learning*, 2013. arXiv:1307.0414.

BibTeX:
```bibtex
@article{goodfellow2013challenges,
  title   = {Challenges in Representation Learning: A Report on Three Machine Learning Contests},
  author  = {Goodfellow, Ian J. and Erhan, Dumitru and Carrier, Pierre Luc and Courville, Aaron
             and Mirza, Mehdi and Hamner, Ben and Cukierski, Will and Tang, Yichuan and Thaler, David
             and Lee, Dong-Hyun and Zhou, Yingbo and Ramaiah, Chetan and Feng, Fangxiang and Li, Ruifan
             and Wang, Xiaojie and Athanasakis, Dimitris and Shawe-Taylor, John and Milakov, Maxim
             and Park, John and Ionescu, Radu and Popescu, Marius and Grozea, Cristian and Bergstra, James
             and Xie, Jingjing and Romaszko, Lukasz and Xu, Bing and Chuang, Zhang and Bengio, Yoshua},
  journal = {arXiv preprint arXiv:1307.0414},
  year    = {2013}
}
```

### Properties

| Property | Value |
|---|---|
| Images | 35,887 grayscale, 48×48 |
| Classes | 7 (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) |
| Split (official) | Training 28,709 / PublicTest 3,589 / PrivateTest 3,589 |
| Format (original) | Single `fer2013.csv` (`emotion`, `pixels`, `Usage` columns) |
| Annotations | 1 label per image (noisy, imperfect — this is a known limitation) |

### Split convention used in this project

| Official usage | Folder used here |
|---|---|
| `Training` | `train/` |
| `PublicTest` | `validation/` |
| `PrivateTest` | `test/` |

> All model selection is done on `PublicTest` (validation); final test numbers use the unseen `PrivateTest` split.

---

## 2. FER+ (FERPlus)

### Original source

- **Dataset:** FER+ — Microsoft's re-annotation of FER-2013 with 10 crowd-sourced labels per image.
- **Primary reference:** Microsoft Research. FER+ uses the **exact same 35,887 images** as FER-2013; only the labels differ.
- **Official code + labels:** https://github.com/microsoft/FERPlus (`fer2013new.csv`)
- **License:** MIT (see `LICENSE.md` in the FERPlus repo).

### Canonical citation

> Emad Barsoum, Cha Zhang, Cristian Canton Ferrer, and Zhengyou Zhang. **Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution.** In *Proceedings of the 18th ACM International Conference on Multimodal Interaction (ICMI)*, pages 279–283, 2016. DOI: 10.1145/2993148.2993165.

BibTeX:
```bibtex
@inproceedings{barsoum2016training,
  title     = {Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution},
  author    = {Barsoum, Emad and Zhang, Cha and Canton Ferrer, Cristian and Zhang, Zhengyou},
  booktitle = {Proceedings of the 18th ACM International Conference on Multimodal Interaction (ICMI)},
  pages     = {279--283},
  year      = {2016},
  doi       = {10.1145/2993148.2993165}
}
```

### Properties

| Property | Value |
|---|---|
| Images | Same 35,887 as FER-2013 (48×48 grayscale) |
| Labels | 10 annotators per image over 10 categories (8 emotions + unknown + NF) |
| Emotion classes | neutral, happiness, surprise, sadness, anger, disgust, fear, contempt |
| Split | Same as FER-2013 (Training / PublicTest / PrivateTest) |

### Mapping to 7-class schema used here

This project maps FER+ labels onto the 7-class FER-2013 schema by folding **contempt → neutral** and ignoring `unknown`/`NF` votes:

| FER+ emotion | FER-2013 class index | Label |
|---|---|---|
| anger | 0 | Angry |
| disgust | 1 | Disgust |
| fear | 2 | Fear |
| happiness | 3 | Happy |
| sadness | 4 | Sad |
| surprise | 5 | Surprise |
| neutral | 6 | Neutral |
| **contempt** | **6** | **Neutral** (folded) |

Two label modes are exported (see `data/ferplus/labels.npz`):
- `hard`: majority-vote (argmax over the 8 emotion votes, then mapped to 7 classes)
- `soft_7`: normalized 7-class probability vector (contempt votes added into neutral, renormalized)

---

## 3. RAF-DB (Real-world Affective Faces Database)

### Original source

- **Dataset:** Real-world Affective Faces Database (RAF-DB)
- **Primary reference:** Institute of Automation, Chinese Academy of Sciences (CASIA) & Beijing University of Posts and Telecommunications.
- **Official site:** http://www.whdeng.cn/raf/model1.html
- **License:** Non-commercial academic research use only.

### Canonical citation

> Shan Li, Weihong Deng, and JunPing Du. **Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild.** In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 2584–2593, 2017.

BibTeX:
```bibtex
@inproceedings{li2017reliable,
  title     = {Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild},
  author    = {Li, Shan and Deng, Weihong and Du, JunPing},
  booktitle = {2017 {IEEE} Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {2584--2593},
  year      = {2017},
  organization = {IEEE}
}
```

### Properties & Adaptation

| Property | Value |
|---|---|
| Original Images | 15,339 aligned facial images (100×100 RGB) |
| Adapted Images | 48×48 Grayscale ($L$-mode lossless PNG, Lanczos downsampling) |
| Split (official) | Training 12,271 / Test 3,068 |
| Validation Split | 10% carved from training (1,227 samples, fixed seed 42, `val_split_indices.txt`) |
| Classes | 7 basic expressions |

### RAF-DB ↔ FER-2013 Label Mapping

| RAF-DB raw label | FER-2013 class index | Emotion |
|---|---|---|
| 1 | 5 | Surprise |
| 2 | 2 | Fear |
| 3 | 1 | Disgust |
| 4 | 3 | Happiness |
| 5 | 4 | Sadness |
| 6 | 0 | Anger |
| 7 | 6 | Neutral |

---

## 4. Acquisition & Build (Reproducibility)

### Raw files

| File / Folder | Origin | Notes |
|---|---|---|
| `fer2013.csv` | Kaggle FER-2013 | 1 CSV, 35,887 images + header = 35,888 lines |
| `fer2013new.csv` | Microsoft FERPlus repo | 10-annotator votes, same order, 35,887 rows + header |
| `data/rafdb/aligned/` + `list_patition_label.txt` | RAF-DB official release | Aligned face crops and partition list |

### Download

```bash
./scripts/fetch_datasets.sh
# FER+ labels auto-download from GitHub; FER-2013 and RAF-DB require standard academic access.
```

### Build Commands

```bash
# 1. FER-2013 -> data/fer2013/{train,validation,test}/{0..6}/*.png (lossless)
python -m fer.scripts.prepare_fer2013 --csv data/_sources/fer2013.csv --out data/fer2013

# 2. FER+ -> data/ferplus/{train,validation,test}/{0..6}/*.png + labels.npz
python -m fer.scripts.prepare_ferplus --fer data/_sources/fer2013.csv \
    --ferplus data/_sources/fer2013new.csv --out data/ferplus

# 3. RAF-DB -> data/rafdb/{train,validation,test}/{0..6}/*.png (48x48 1ch)
python -m fer.data.rafdb --in data/rafdb --out data/rafdb
```

### Verification

- All images are converted losslessly into 48×48 `L`-mode PNG (`compress_level=0`).
- RAF-DB downsampling utilizes area-preserving Lanczos filtering (`Image.Resampling.LANCZOS`).
- Partition sample counts:
  - **FER-2013 / FERPlus:** Train $28,709$ / Validation $3,589$ / Test $3,589$.
  - **RAF-DB:** Train $11,044$ / Validation $1,227$ / Test $3,068$.

---

## 5. Notes for the Manuscript

- Cite **Goodfellow et al. 2013** for FER-2013, **Barsoum et al. 2016** for FER+, and **Li et al. 2017** for RAF-DB.
- When describing cross-dataset evaluation, state that RAF-DB is evaluated **zero-shot** using the exact champion FER-2013 recipe and $\alpha=0.5$ without dataset-specific tuning.
- Note that contempt $\to$ neutral folding is applied on FERPlus to standardize across 7 basic emotions.
