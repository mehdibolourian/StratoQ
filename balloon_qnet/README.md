# balloon_qnet

Repository containing NetSquid simulator of balloon-based quantum networks including downlink, uplink and horizontal free-space channels. 

[![DOI](https://zenodo.org/badge/860917433.svg)](https://doi.org/10.5281/zenodo.15388481)

![balloon_net_example](spherical_earth.png)

## Article

The article assosciated to this repository can be currently found on arXiv, under the name [Free-space model for balloon-based quantum networks (arXiv:2412.03356)](https://arxiv.org/abs/2412.03356). 

If you are planning to use this code or data in your research, please cite:

```
@misc{karakostaamarantidou2024freespacemodelballoonbasedquantum,
      title={Free-space model for a balloon-based quantum network}, 
      author={Ilektra Karakosta-Amarantidou and Raja Yehia and Matteo Schiavon},
      year={2024},
      eprint={2412.03356},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2412.03356}, 
}
```

## Setup

For the StratoQ paper runs, use the notebooks and setup instructions in the parent directory.

The analytical model runs with NumPy, SciPy, pandas, xarray, and a locally compiled LOWTRAN7 extension. The original discrete-event simulations additionally require an account and installation of [NetSquid](https://netsquid.org/).

To run this bundled project on its own, install a C compiler and GNU Fortran and use Python 3.12 or newer.

```sh
python -m pip install -e '.[build,studies]'
(
  cd balloon_qnet/lowtran_piccia
  FFLAGS=-std=legacy python -m numpy.f2py -c --backend meson -m lowtran7 fortran/lowtran7.f
)
```

The LOWTRAN source is adapted from [lowtran-piccia](https://github.com/francescopiccia/lowtran-piccia).

## Structure
This is the main structure of this repository:
```
balloon_qnet/
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml
├── spherical_earth.png
├── balloon_qnet/
├── data/
├── Plot files/
└── Studies/
```
In particular:
* `balloon_qnet` contains the source code of the package, including the necessary modules and the compiled version of `lowtran-piccia`.
* `Studies` has the scripts used to generate the different scenarios presented in the paper.
* `Data` contains the data included in the paper, which are the outputs of the scripts in `.txt` format. 
* `Plot files` are the scripts used to generate the plots in the paper for each scenario considered.

## Contributors

Ilektra Karakosta-Amarantidou - University of Padova - [ilektra.karakostaamarantidou@unipd.it](mailto:ilektra.karakostaamarantidou@unipd.it) \
Raja Yehia - ICFO - [raja.yehia@icfo.eu](mailto:raja.yehia@icfo.eu) \
Matteo Schiavon - LIP6 (Sorbonne University) - [matteo.schiavon@lip6.fr](mailto:matteo.schiavon@lip6.fr)


## License

This project is licensed under the MIT License. See the `LICENSE` file for details.