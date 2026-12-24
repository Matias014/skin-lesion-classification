# Dziennik decyzji

## 1. Zbiór danych: PAD-UFES-20

- **Data:** 2026-12-12
- **Decyzja:** kategoria A (klasyfikacja obrazów), zbiór A3 PAD-UFES-20.
- **Alternatywy:** PlantDoc (A1), FMD (A13), ELPV (A7).
- **Uzasadnienie:** zdjęcia ze smartfonów, czyli warunki zbliżone do tego, co dostanie API. Zbiór jest mały (2298 obrazów), więc trening mieści się w darmowym GPU. Ma też realne problemy do rozwiązania: silne niezbalansowanie klas i wiele zdjęć od jednego pacjenta.
- **Odnośnik:** `README.md`

## 2. Model bazowy: ResNet18

- **Data:** 2026-12-19
- **Decyzja:** `resnet18` z wagami ImageNet.
- **Alternatywy:** `efficientnet_b0`, `mobilenet_v3_large`.
- **Uzasadnienie:** ResNet18 ma tylko zwykłe konwolucje, BatchNorm i ReLU, a takie warstwy dobrze znoszą statyczną kwantyzację INT8. EfficientNet i MobileNetV3 mają konwolucje depthwise i aktywacje SiLU/hardswish, które po INT8 zwykle tracą więcej. 11,7 mln parametrów to dość mało jak na 1600 obrazów treningowych, a sieć znamy z lab09. W literaturze jest też wynik dla ResNet18 na tym zbiorze przy podziale po pacjencie, więc mamy z czym się porównać.
- **Odnośnik:** porównanie wyników po kwantyzacji (checkpoint 2)

## 3. Trening na Kaggle

- **Data:** 2026-12-19
- **Decyzja:** trening w notebooku Kaggle (GPU T4).
- **Alternatywy:** Google Colab, trening lokalny.
- **Uzasadnienie:** lokalna karta NVIDIA nie działa (brak sterownika). Kaggle podaje stały limit ok. 30 h GPU tygodniowo, dataset wgrywa się raz, a „Save & Run All” liczy w tle bez otwartej przeglądarki. Colab nie publikuje limitów dla darmowego konta i rozłącza bezczynne sesje.
- **Odnośnik:** [dokumentacja Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)

## 4. Podział po pacjencie

- **Data:** 2026-12-24
- **Decyzja:** jeden podział train/val/test ok. 71/14/14% przez `StratifiedGroupKFold` z grupą `patient_id`, ziarno 42.
- **Alternatywy:** losowy podział po obrazach, podział po zmianie (`lesion_id`), 5-krotna walidacja krzyżowa.
- **Uzasadnienie:** 64% obrazów należy do pacjentów z kilkoma zdjęciami. Przy losowym podziale ta sama zmiana trafiłaby do treningu i testu. Podział po zmianie też nie wystarcza, bo ten sam pacjent może mieć kilka zmian. W pracy z Mathematics (2026) taki podział zawyżał macro-F1 o ok. 4,75 pkt proc. Stratyfikacja trzyma proporcje klas, co jest ważne przy 52 czerniakach. Walidacja krzyżowa dałaby stabilniejszy wynik, ale każdy wariant trzeba by trenować 5 razy, a dalsze etapy (ONNX, INT8, benchmark) potrzebują jednego modelu i jednego stałego testu.
- **Odnośnik:** `src/split.py`, `results/splits.csv`, `notebooks/01_eda.ipynb` (sekcje 4 i 8)

## 5. Usunięcie duplikatów ze sprzecznymi etykietami

- **Data:** 2026-12-24
- **Decyzja:** przed podziałem usuwam oba obrazy z pary prawie identycznych zdjęć, jeśli mają różne etykiety (26 obrazów), a przy zgodnej etykiecie zostawiam jeden (usuwam 3). Zostaje 2269 obrazów.
- **Alternatywy:** zostawić wszystko, zostawić jeden losowy obraz z pary.
- **Uzasadnienie:** 16 par zdjęć tego samego pacjenta jest przypisanych do dwóch różnych zmian, w 13 z nich z różną diagnozą. Model dostaje cały obraz i nie da się ustalić, której zmiany dotyczy etykieta. Wybór jednej z etykiet byłby zgadywaniem. Duplikaty szukane są przez dHash 16×16 z progiem 10. Pierwsza próba z dHash 8×8 dała ponad 1000 fałszywych par między różnymi pacjentami.
- **Odnośnik:** `src/split.py` (`remove_duplicates`), `results/removed_duplicates.csv`, `notebooks/01_eda.ipynb` (sekcja 7)

## 6. Model korzysta tylko z obrazu

- **Data:** 2026-12-24
- **Decyzja:** dane kliniczne z `metadata.csv` (wiek, wywiad, objawy) nie są wejściem modelu.
- **Alternatywy:** model łączący obraz i dane kliniczne (np. MetaBlock).
- **Uzasadnienie:** API ma przyjmować samo zdjęcie. Część danych klinicznych ma ok. 35% braków. Dane kliniczne poprawiają wynik o kilka punktów, ale to nie jest celem projektu.
- **Odnośnik:** `notebooks/01_eda.ipynb` (sekcja 6)

## 7. Zmniejszony zbiór pod Kaggle

- **Data:** 2026-12-24
- **Decyzja:** obrazy skalowane tak, żeby krótszy bok miał 384 px (mniejszych nie powiększam), zapisane jako PNG w układzie `train/val/test/<klasa>/` dla `ImageFolder`. Archiwum ma 427 MB zamiast 3,4 GB.
- **Alternatywy:** oryginalne obrazy, 256 px, JPEG.
- **Uzasadnienie:** mediana rozdzielczości to 780 px, a sieć dostaje 224×224, więc oryginały to głównie niepotrzebny rozmiar i wolne wczytywanie. 384 px zostawia zapas na losowe wycinanie przy augmentacji. PNG, bo nie chcę dokładać artefaktów JPEG. Przy okazji RGBA jest zamieniane na RGB, a kanał alfa we wszystkich plikach jest pełny, więc nic nie ginie. API dostaje oryginał, więc po drodze jest jedno skalowanie mniej niż w treningu. Sprawdzę to przy teście zgodności preprocessingu.
- **Odnośnik:** `src/prepare_data.py`

## 8. Wybór modelu po macro-F1 na walidacji

- **Data:** 2026-12-24
- **Decyzja:** hiperparametry i najlepszą epokę wybieram po macro-F1 na zbiorze walidacyjnym. Test liczę raz, dla wybranego wariantu.
- **Alternatywy:** dokładność (jak w lab09), strata walidacyjna.
- **Uzasadnienie:** przy niezbalansowaniu 16:1 klasyfikator zawsze zwracający BCC ma 37% dokładności i macro-F1 0,09. Dokładność nagradza dobre wyniki na BCC i ACK, a macro-F1 traktuje każdą klasę jednakowo.
- **Odnośnik:** `notebooks/02_baseline.ipynb`, `results/experiments.csv`

## 9. Baseline bez uczenia głębokiego

- **Data:** 2026-12-24
- **Decyzja:** dwa punkty odniesienia: klasa większościowa oraz histogram HSV + HOG z regresją logistyczną (`class_weight="balanced"`).
- **Alternatywy:** liniowy SVM jak w lab07, ResNet18 uczony od zera.
- **Uzasadnienie:** klasa większościowa pokazuje dolną granicę. Cechy klasyczne pokazują, ile da się osiągnąć bez sieci, metodami z wcześniejszych zajęć. Wynik na teście: macro-F1 0,09 i 0,25. ResNet18 od zera zostanie dodany przy treningu jako trzeci wariant, tak jak w lab09.
- **Odnośnik:** `notebooks/02_baseline.ipynb`, `results/experiments.csv`

## 10. Augmentacja danych treningowych

- **Data:** 2026-12-24
- **Decyzja:** losowy wycinek 50–100% obrazu (`RandomResizedCrop`), odbicia w poziomie i w pionie, obrót o 90° z prawdopodobieństwem 0,5 i lekki `ColorJitter` (jasność i kontrast 0,2, nasycenie 0,1).
- **Alternatywy:** brak augmentacji, transformacja z lab09 (wycinek i odbicie w poziomie), obrót o dowolny kąt.
- **Uzasadnienie:** 1620 obrazów treningowych to mało dla sieci z 11 mln parametrów, a baseline z HOG pokazał, jak szybko model zapamiętuje trening. Zdjęcia zmian skórnych nie mają ustalonej orientacji, więc odbicia i obroty o 90° dają 8 poprawnych wersji każdego obrazu. `ColorJitter` symuluje różne oświetlenie przy zdjęciach telefonem. Zmiana koloru jest mała, bo kolor zmiany jest ważną cechą diagnostyczną. Obrót o dowolny kąt odrzuciłem, bo na podglądzie dawał czarne rogi.
- **Odnośnik:** `notebooks/03_training.ipynb` (sekcja 1)

## 11. Preprocessing walidacyjny bez wycinania środka

- **Data:** 2026-12-24
- **Decyzja:** obraz skalowany od razu do 224×224 (`Resize((224, 224))`), normalizacja statystykami ImageNet.
- **Alternatywy:** `Resize(256)` + `CenterCrop(224)`, jak w wagach ImageNet i w lab09.
- **Uzasadnienie:** 99,6% obrazów jest kwadratowych, więc skalowanie do kwadratu ich nie zniekształca. `CenterCrop` obcina ok. 12% obrazu przy krawędziach, a zmiana nie zawsze jest na środku. Pojedyncze skalowanie łatwo też wiernie odtworzyć w API przez Pillow i NumPy. Statystyki ImageNet, bo backbone był uczony na tak znormalizowanych danych.
- **Odnośnik:** `notebooks/03_training.ipynb` (sekcja 1)
