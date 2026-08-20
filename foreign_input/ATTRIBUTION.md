# Foreign input — sources and licences

These images are **not** from the Kaggle training dataset. They come from
Wikimedia Commons and were chosen to test the model on input it has never
seen: different hands, different lighting, and — most importantly —
backgrounds that are not the training set's green screen.

All are reused under CC BY-SA, which requires attribution.

| File | Gesture | Source | Author | Licence |
|---|---|---|---|---|
| `rock_1.png` | fist | [Rock-paper-scissors (rock).png](https://commons.wikimedia.org/wiki/File:Rock-paper-scissors_(rock).png) | Sertion | CC BY-SA 3.0 |
| `paper_1.png` | flat hand | [Rock-paper-scissors (paper).png](https://commons.wikimedia.org/wiki/File:Rock-paper-scissors_(paper).png) | Sertion | CC BY-SA 3.0 |
| `scissors_1.png` | V sign | [Rock-paper-scissors (scissors).png](https://commons.wikimedia.org/wiki/File:Rock-paper-scissors_(scissors).png) | Sertion | CC BY-SA 3.0 |
| `rock_2.jpg` | fist | [Clenched fist.jpg](https://commons.wikimedia.org/wiki/File:Clenched_fist.jpg) | Genusfotografen (Tomas Gunnarsson) / Wikimedia Sverige | CC BY-SA 4.0 |
| `paper_2.png` | flat palm | [Right Hand Palm.png](https://commons.wikimedia.org/wiki/File:Right_Hand_Palm.png) | Eyefive45 | CC BY-SA 4.0 |

Licence texts: [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Why these five

Between them they cover all three classes across four different backgrounds
(black, white, grey, speckled). None resembles the uniform green background
that every training image shares, which is the point: they measure whether the
model learned the *gesture* or merely the *scene*.
