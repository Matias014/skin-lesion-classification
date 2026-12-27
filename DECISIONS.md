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
- **Uzasadnienie:** ResNet18 ma tylko zwykłe konwolucje, BatchNorm i ReLU, a takie warstwy dobrze znoszą statyczną kwantyzację INT8. EfficientNet i MobileNetV3 mają konwolucje depthwise i aktywacje SiLU/hardswish, które po INT8 zwykle tracą więcej. To najmniejszy ResNet z listy (11,7 mln parametrów), więc przy 1600 obrazach treningowych łatwiej go nie przeuczyć niż ResNet50. W literaturze jest też wynik dla ResNet18 na tym zbiorze przy podziale po pacjencie, więc jest się z czym porównać.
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
- **Uzasadnienie:** 64% obrazów należy do pacjentów z kilkoma zdjęciami. Przy losowym podziale ta sama zmiana trafiłaby do treningu i testu. Podział po zmianie też nie wystarcza, bo ten sam pacjent może mieć kilka zmian. W pracy z Mathematics (2026) taki podział zawyżał macro-F1 o 9,6 pkt proc. dla modelu z danymi klinicznymi i o 4,75 pkt proc. (bez istotności statystycznej) dla modelu na samych obrazach. Stratyfikacja zachowuje proporcje klas, co jest ważne przy 52 czerniakach. Walidacja krzyżowa dałaby stabilniejszy wynik, ale każdy wariant trzeba by trenować 5 razy, a dalsze etapy (ONNX, INT8, benchmark) potrzebują jednego modelu i jednego stałego testu.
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
- **Uzasadnienie:** API ma przyjmować samo zdjęcie. Część danych klinicznych ma ok. 35% braków. W literaturze dane kliniczne poprawiają wynik o kilka punktów procentowych, ale połączenie obrazu z metadanymi nie jest celem projektu.
- **Odnośnik:** `notebooks/01_eda.ipynb` (sekcja 6)

## 7. Zmniejszony zbiór pod Kaggle

- **Data:** 2026-12-24
- **Decyzja:** obrazy skalowane tak, żeby krótszy bok miał 384 px (mniejszych nie powiększam), zapisane jako PNG w układzie `train/val/test/<klasa>/` dla `ImageFolder`. Archiwum ma 427 MB zamiast 3,4 GB.
- **Alternatywy:** oryginalne obrazy, 256 px, JPEG.
- **Uzasadnienie:** mediana rozdzielczości to 780 px, a sieć dostaje 224×224, więc oryginały niepotrzebnie zajmują miejsce i wolno się wczytują. 384 px zostawia zapas na losowe wycinanie przy augmentacji. PNG, bo nie chcę dokładać artefaktów JPEG. Przy okazji RGBA jest zamieniane na RGB, a kanał alfa we wszystkich plikach jest pełny, więc nic nie ginie. API dostaje oryginał, więc po drodze jest jedno skalowanie mniej niż w treningu. Sprawdzę to przy teście zgodności preprocessingu.
- **Odnośnik:** `src/prepare_data.py`

## 8. Wybór modelu po macro-F1 na walidacji

- **Data:** 2026-12-24
- **Decyzja:** hiperparametry i najlepszą epokę wybieram po macro-F1 na zbiorze walidacyjnym. Test liczę raz, dla wybranego wariantu.
- **Alternatywy:** dokładność, strata walidacyjna.
- **Uzasadnienie:** przy niezbalansowaniu 16:1 klasyfikator zawsze zwracający BCC ma 37% dokładności i macro-F1 0,09. Dokładność zależy głównie od BCC i ACK, a macro-F1 traktuje każdą klasę jednakowo.
- **Odnośnik:** `notebooks/02_baseline.ipynb`, `results/experiments.csv`

## 9. Baseline bez uczenia głębokiego

- **Data:** 2026-12-24
- **Decyzja:** dwa punkty odniesienia: klasa większościowa oraz histogram HSV + HOG z regresją logistyczną (`class_weight="balanced"`).
- **Alternatywy:** liniowy SVM, ResNet18 uczony od zera.
- **Uzasadnienie:** klasa większościowa pokazuje dolną granicę. Cechy klasyczne pokazują, ile da się osiągnąć bez sieci. Wynik na teście: macro-F1 0,09 i 0,25. ResNet18 od zera zostanie dodany przy treningu jako trzeci wariant.
- **Odnośnik:** `notebooks/02_baseline.ipynb`, `results/experiments.csv`

## 10. Augmentacja danych treningowych

- **Data:** 2026-12-24
- **Decyzja:** losowy wycinek 50–100% obrazu (`RandomResizedCrop`), odbicia w poziomie i w pionie, obrót o 90° z prawdopodobieństwem 0,5 i lekki `ColorJitter` (jasność i kontrast 0,2, nasycenie 0,1).
- **Alternatywy:** brak augmentacji, tylko wycinek i odbicie w poziomie, obrót o dowolny kąt.
- **Uzasadnienie:** 1620 obrazów treningowych to mało dla sieci z 11 mln parametrów, a baseline z HOG pokazał, jak szybko model zapamiętuje trening. Zdjęcia zmian skórnych nie mają ustalonej orientacji, więc odbicia i obroty o 90° dają 8 poprawnych wersji każdego obrazu. `ColorJitter` symuluje różne oświetlenie przy zdjęciach telefonem. Kolory zmieniam tylko lekko, bo barwa zmiany skórnej jest ważną cechą diagnostyczną. Obrót o dowolny kąt odrzuciłem, bo na podglądzie dawał czarne rogi.
- **Odnośnik:** `notebooks/03_training.ipynb` (sekcja 1)

## 11. Preprocessing walidacyjny bez wycinania środka

- **Data:** 2026-12-24
- **Decyzja:** obraz skalowany od razu do 224×224 (`Resize((224, 224))`), normalizacja statystykami ImageNet.
- **Alternatywy:** `Resize(256)` + `CenterCrop(224)`, jak w preprocessingu wag ImageNet.
- **Uzasadnienie:** 99,6% obrazów jest kwadratowych, więc skalowanie do kwadratu ich nie zniekształca. `CenterCrop` obcina ok. 12% obrazu przy krawędziach, a zmiana nie zawsze jest na środku. Pojedyncze skalowanie łatwo też wiernie odtworzyć w API przez Pillow i NumPy. Statystyki ImageNet, bo backbone był uczony na tak znormalizowanych danych.
- **Odnośnik:** `notebooks/03_training.ipynb` (sekcja 1)

## 12. Fine-tuning całej sieci

- **Data:** 2026-12-26
- **Decyzja:** dalej używam ResNet18 uczonego w całości (fine-tuning), backbone z krokiem uczenia 0,001, warstwa `fc` z 0,01. Wagi z najlepszej epoki (17.) są w `models/resnet18_finetune.pt`.
- **Alternatywy:** zamrożony backbone (uczona tylko `fc`), ResNet18 uczony od zera.
- **Uzasadnienie:** na walidacji fine-tuning ma macro-F1 0,60, zamrożony backbone 0,47, a sieć od zera 0,32 (HSV + HOG: 0,28). Różnica 0,13 między fine-tuningiem a zamrożonym backbone'em jest dużo większa niż wahania między epokami (ok. 0,03), więc nie jest przypadkowa. Cechy z ImageNet trzeba douczyć, bo zdjęcia zmian skórnych wyglądają inaczej niż obrazy z ImageNet. Czas treningu jest podobny (5–6 min na T4), więc koszt nie przemawia za zamrożonym wariantem. Fine-tuning się przeucza (macro-F1 0,78 na treningu), co sprawdzę w kolejnych próbach.
- **Odnośnik:** `notebooks/03_training.ipynb`, `results/training/learning_curves.png`, `results/experiments.csv`

## 13. Wagi w stracie, bez dodatkowej regularyzacji

- **Data:** 2026-12-26
- **Decyzja:** zostaję przy fine-tuningu z wagami klas w stracie i `weight_decay` 1e-4, bez dropoutu. Model końcowy to dalej `models/resnet18_finetune.pt` z `03_training.ipynb` (macro-F1 0,602 na walidacji).
- **Alternatywy:** `WeightedRandomSampler` zamiast wag w stracie (0,610), `weight_decay` 1e-3 (0,602), dropout 0,5 przed `fc` (0,577).
- **Uzasadnienie:** to samo ustawienie z trzema ziarnami daje 0,602 ± 0,005 (zakres 0,596–0,606), więc różnica samplera (+0,008) i większego `weight_decay` (0) mieści się w szumie. Sampler przy tym mocniej się przeucza (macro-F1 na treningu 0,87 zamiast 0,79). Dropout pogarsza wynik o ok. 0,025. Wybór samplera tylko dlatego, że ma najwyższy wynik na walidacji z 7 czerniakami, byłby dopasowaniem do szumu. Przy równych wynikach zostaję przy prostszym i już sprawdzonym wariancie.
- **Odnośnik:** `notebooks/04_experiments.ipynb`, `results/training/experiments_curves.png`, `results/experiments.csv`

## 14. Próg „unknown” na pewności z softmaxa

- **Data:** 2026-12-27
- **Decyzja:** jeśli najwyższe prawdopodobieństwo z softmaxa jest mniejsze niż 0,51, model zwraca `unknown`. Próg to największa wartość (zaokrąglona w dół do 0,01), przy której na walidacji odrzucone jest najwyżej 10% obrazów. Regułę ustaliłem przed policzeniem testu.
- **Alternatywy:** próg dający określoną dokładność na przyjętych (np. 80%), osobny próg dla każdej klasy, brak progu.
- **Uzasadnienie:** model myli się w ok. 35% przypadków, a pewność błędnych i poprawnych predykcji mocno się nakłada, więc wysoki próg odrzucałby głównie poprawne odpowiedzi. Dokładność 80% na przyjętych wymagałaby progu 0,92 i odrzucenia ok. 63% obrazów walidacyjnych. Osobne progi dla klas przy 7–8 czerniakach w walidacji byłyby dobrane do pojedynczych obrazów. Na teście próg odrzuca 16% obrazów, z czego 65% to błędy, a dokładność na przyjętych rośnie z 0,64 do 0,69. Próg nie wykrywa zdjęć, które nie przedstawiają zmian skórnych: kot, kawa i inne zdjęcia z `skimage.data` dostały klasę z pewnością 0,65–0,99.
- **Odnośnik:** `notebooks/05_evaluation.ipynb` (sekcje 2, 3 i 6), `results/evaluation/test_metrics.json`
