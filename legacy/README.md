# legacy

Stari kod i notebooki, samo za referencu. Ništa iz aktivnog dijela projekta ne uvozi ove fajlove.

* `scripts/`: skripte koje su ranije bile u korijenu projekta.
* `notebooks/`: raniji notebooki, sa sačuvanim izlazima.

Fajlovi su premješteni bez izmjena, pa relativne putanje u njima više ne moraju važiti.

`notebooks/dataset_preparation.ipynb` je notebook iz kojeg je nastao `outputs/dataset_v2`. Njegova logika je sada u
`src/data/`, a novi kod daje iste izlaze bajt po bajt. Trening je i dalje u `notebooks/train_eval_dataset_v2.ipynb`.
