# Klasyfikacja zmian skórnych

## Opis projektu

Projekt realizowany w ramach przedmiotu AiPO. Jego celem jest klasyfikacja obrazów zmian skórnych z wykorzystaniem metod uczenia maszynowego i transfer learningu.

## Zbiór danych – PAD-UFES-20

W projekcie wykorzystywany jest zbiór danych **PAD-UFES-20**, zawierający obrazy zmian skórnych wykonane za pomocą smartfonów.

- Liczba obrazów: 2298
- Liczba klas: 6
- Format obrazów: PNG
- Plik z metadanymi: `metadata.csv`
- Licencja: CC BY 4.0

**Źródło danych:** [PAD-UFES-20 – Mendeley Data](https://data.mendeley.com/datasets/zr7vgbcyr2/1)

## Struktura repozytorium

```
data/                  dane (poza repozytorium)
notebooks/
  01_eda.ipynb         analiza danych
  02_baseline.ipynb    baseline bez uczenia głębokiego
  03_training.ipynb    trening ResNet18 (Kaggle)
  04_experiments.ipynb dodatkowe eksperymenty z fine-tuningiem (Kaggle)
  05_evaluation.ipynb  ocena na teście, próg „unknown”
  06_error_analysis.ipynb  10 najgorszych przykładów z testu
src/
  split.py             usuwanie duplikatów i podział po pacjencie
  prepare_data.py      zmniejszony zbiór pod Kaggle
  experiments.py       zapis uruchomień do results/experiments.csv
results/               podział, log eksperymentów, wykresy
  training/            krzywe uczenia i historia treningu
  evaluation/          wyniki na teście, macierz pomyłek, predykcje
models/
  resnet18_finetune.pt wagi najlepszego modelu
DECISIONS.md           dziennik decyzji
```

## Uruchomienie

Środowisko (Python 3.12):

```
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
```

Dane: pobrać zbiór z Mendeley Data, rozpakować archiwa ze zdjęciami i ułożyć tak:

```
data/metadata.csv
data/images/*.png
```

Podział i przygotowanie danych:

```
python src/split.py
python src/prepare_data.py
```

`split.py` zapisuje `results/splits.csv` (jest już w repozytorium), a `prepare_data.py` tworzy `data/prepared/` i archiwum `data/pad_ufes_20_prepared.zip`, które wgrywa się na Kaggle jako dataset.
