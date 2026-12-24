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
