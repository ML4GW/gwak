# GWAK 2.0 🥑🦾

This repo is dedicated to the updated version of the algorithm presented in the [MLST](https://iopscience.iop.org/article/10.1088/2632-2153/ad3a31). 

![DALL·E 2024-06-07 15 21 58 - A futuristic and artistic version of an avocado  The avocado is designed with sleek, metallic textures and glowing neon pink and yellow accents  The s](https://github.com/ML4GW/gwak2/assets/4249113/f396688b-125e-48f1-bbd5-48f3c9854e8e&key_width=80)

The current projects include
- [`data`](./gwak/data/README.md) - Scripts for generating training and testing data
- [`train`](./gwak/train/README.md) - Pytorch (lightning) code for training neural-networks
- [`deploy`](./gwak/deploy/README.md) - Triton wapper (hermes) code to deploy trained neural-networks

The repo includes implementation of both `gwak1` and `gwak2`, where the configs for `gwak1` live in the corresponding folder and in the `Snakefile` the corresponding rules have `_gwak1`.

The project uses `uv`,and `Snakemake` to run the code. Follow installation instructions below to prepare your environment.


## Installation ⚙️
### Enviroment installation

### First: Install uv, python, Snakemake, and htgettoken  ###
You might need to remove the base snakemake if you have one already. 
```
$ curl -LsSf https://astral.sh/uv/0.13.9/install.sh | sh
$ uv python install 3.11
$ uv tool install snakemake==9.23.1
$ uv tool install htgettoken==2.2
```
### Second: Bootstrap GWAK's setups
```
$ git clone git@github.com:ML4GW/gwak.git
$ cd gwak
$ snakemake -c1 gwak_init
$ snakemake -c1 build_containers
```
If you are on CIT and need to send the image to OSDF, use `snakemake -c1 build_containers_to_osdf` instead.
After the initialization, you can check the path settings via `snakemake -c1 gwak_info`. 

Now you are ready to *gwak*! You can run the training by doing
```
$ snakemake -c1 train_all
```
Use `snakemake -c1 condor_train_all` to get specified computational resource if you are on CIT.
For testing by  
```
$ snakemake -c1 scan_all
$ snakemake -c1 benchmark
```
It will genrate timeslide distribution and detection performance at `GWAK_LOUVRE_DIR`.