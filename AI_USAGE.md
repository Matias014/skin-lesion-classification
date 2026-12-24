# Użycie narzędzi AI

## Narzędzia

- Grok Build (asystent AI w edytorze, model Claude Opus)

## Jak używałem AI

Jako asystenta do pisania kodu i wyszukiwania źródeł. Decyzje projektowe (wybór zbioru i modelu, platforma treningowa, sposób podziału danych, usunięcie duplikatów) podejmowałem sam, po omówieniu alternatyw, i opisałem je w `DECISIONS.md`. Kod generowany przez AI przeglądałem, uruchamiałem i sprawdzałem wyniki na wykresach i liczbach, zanim trafił do repozytorium.

## W czym pomagało AI

| Etap | Zakres |
| --- | --- |
| Planowanie | rozpisanie etapów projektu na podstawie wymagań, porównanie Kaggle i Colab |
| Dane | kod podziału po pacjencie i usuwania duplikatów (`src/split.py`), przygotowanie zmniejszonego zbioru (`src/prepare_data.py`) |
| EDA | kod notebooka `01_eda.ipynb`, wyszukanie wyników referencyjnych w literaturze |
| Baseline | kod notebooka `02_baseline.ipynb` i zapisu eksperymentów (`src/experiments.py`) |
| Trening | kod notebooka `03_training.ipynb` na podstawie funkcji `train_model` z lab09 |

## Przykłady, gdy AI się pomyliło

### Wykrywanie duplikatów (dHash 8×8)

AI zaproponowało wyszukiwanie prawie identycznych zdjęć przez dHash 8×8 (64 bity) z progiem odległości 4. Wyszło 1093 pary, z czego 1074 od różnych pacjentów. Gdyby to była prawda, oznaczałoby to ogromny wyciek między podziałami.

Jak wykryłem: obejrzałem kilka par na obrazkach i pokazywały zupełnie różne zmiany, często u różnych osób. Na jednolitej skórze tak mały hash koduje głównie kierunek oświetlenia, a nie treść zdjęcia. Po zmianie na hash 16×16 (256 bitów) widać wyraźną przerwę: pary od tego samego pacjenta mają odległość 0–10, a najbliższa para od różnych pacjentów ma 16. Próg ustawiłem na 10.

### Usuwanie duplikatów po md5

W pierwszej wersji `src/split.py` duplikaty były usuwane po sumie md5, czyli tylko pliki identyczne co do bajta. W EDA dHash 16×16 znalazł jednak 16 par, a md5 tylko 15. Szesnasta para (pacjent PAT_380) to prawie identyczne zdjęcie z etykietami SCC i BCC, zapisane trochę inaczej. Po porównaniu obu list zmieniłem `split.py` tak, żeby używał tego samego dHash co EDA.

Oba przypadki są opisane w `notebooks/01_eda.ipynb` (sekcja 7) i w `DECISIONS.md` (wpis 5).

### Obrót w augmentacji

AI zaproponowało w transformacji treningowej losowy obrót do 20°. Przy szybkim teście na CPU obejrzałem podgląd batcha i na kilku obrazach były czarne rogi po obrocie. W API takich artefaktów nie będzie, a sieć mogłaby się ich uczyć. Zamieniłem to na obrót o 90° wykonywany po wycięciu kwadratu 224×224, który nie zostawia pustych miejsc. Opis jest w `notebooks/03_training.ipynb` (sekcja 1) i w `DECISIONS.md` (wpis 10).
