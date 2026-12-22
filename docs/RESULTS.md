# Results and limitations

Results are copied from saved experiment and device summaries. They were not re-measured while packaging this repository

The team saved 105 labelled trials. The training set combined 1,592 windows from 45 trials. The development set contained 540 windows from 15 trials. Another 30 original trials were reserved for final evaluation. S02 provided 535 inspected windows from 15 P01 trials

Balanced160 adds frequency features and balances training groups. Its mean development accuracy was 76.23% compared with 70.31% for Original128. Standing recall decreased in the three-seed comparison. S02 was inspected during development and cannot be called a fresh final test. S01 and S02 crossed midnight only about 41 minutes apart

The inspected S02 model achieved 83.36% accuracy and 0.819 macro F1. Walking recall was 45/111, or 40.54%. Of 66 missed walking windows, 30 became torso bends, 20 standing and 16 arm raises

All 15 prepared-window board replay cases passed calculation agreement. This does not establish correct activity labels. Mean feature plus inference processing was 195.56 ms. The 35-second empty-area live capture produced 70 background predictions with mean computation 209.22 ms and maximum 211.07 ms. The two-second acquisition wait is excluded

Fresh five-class live validation, new participant and room tests, complete matched baseline timing, peak whole-system memory, power readings and Raspberry Pi deployment remain open. Later chat screenshots showed standing output during a standing check, but no full labelled-run statistics are claimed from those screenshots

Source summaries: `results/model_selection` and `results/device`. Original raw data is omitted. Charts are retained exports from the original Excel workbook. Technical diagrams retain their draw.io sources
