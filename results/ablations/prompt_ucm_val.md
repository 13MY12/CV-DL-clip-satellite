Prompt wording ablation on ucm/val (mR = mean of the 6 recalls, in %; class mAP = search by category, captions hidden).

| Model | Prompt | Example | t2i R@1 | i2t R@1 | mR | class mAP |
|---|---|---|---|---|---|---|
| clip_b32_zeroshot | `raw` | Lots of cars are very closed to each other in the parking lot . | 10.9 | 19.5 | 40.1 | 62.8 |
| clip_b32_zeroshot | `satellite` | a satellite image of lots of cars are very closed to each other in the parking lot . | 10.3 | 22.9 | 37.3 | 50.5 |
| clip_b32_zeroshot | `aerial` **(best)** | an aerial photo of lots of cars are very closed to each other in the parking lot . | 12.1 | 31.9 | 42.8 | 58.8 |
| clip_b32_zeroshot | `satellite_sentence` | a satellite image. Lots of cars are very closed to each other in the parking lot . | 10.0 | 21.0 | 36.9 | 54.4 |
| remoteclip_b32 | `raw` **(best)** | Lots of cars are very closed to each other in the parking lot . | 24.6 | 63.8 | 70.7 | 93.7 |
| remoteclip_b32 | `satellite` | a satellite image of lots of cars are very closed to each other in the parking lot . | 23.4 | 58.6 | 69.0 | 84.7 |
| remoteclip_b32 | `aerial` | an aerial photo of lots of cars are very closed to each other in the parking lot . | 23.2 | 58.6 | 68.2 | 85.7 |
| remoteclip_b32 | `satellite_sentence` | a satellite image. Lots of cars are very closed to each other in the parking lot . | 23.1 | 56.2 | 67.9 | 82.8 |
