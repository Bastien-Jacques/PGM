"""Run names of the default pipeline, shared by run_all.py and the analysis scripts.

Each training script builds the name of its run from its arguments (see the run_name line of the script).
The names below are those obtained with the default arguments. If you change an argument that appears
in a name, pass the new name to the analysis scripts (each one lists its options with --help).
"""

VAE = "vae_ffg_h100_tanh_seed0"          # reference VAE: encoder 784-100-4, decoder 2-100-784, tanh (Cremer et al., Fig. 2)
MNIST = "mnist_bin"                      # statically binarized MNIST: 50 000 train, 10 000 validation, 10 000 test
SPLIT = "val"
FIG2_IDXS = [0, 1, 2, 1056, 394, 221, 291]                         # validation images shown in fig2.py

MORPH = "morph_val0_1_N1000"             # x_alpha = (1 - alpha) x_0 + alpha x_1, validation images 0 and 1, 1001 values of alpha
FFG_PATH = f"optffg_{MORPH}_initprior_K20_seed0"                    # F-VI, FFG family, every image of the path, best of 20 starts
FLOW_T = f"optsharedflow_{MORPH}_L8_h32_annA0.5_weight3.0_seed0"   # shared-flow F-VI, step A: the shared flow T
FLOW_RESTARTS = f"restarts_{FLOW_T}_K10_seed0"                     # shared-flow F-VI with T frozen, 10 random starts per image
CONT = f"cont_{FLOW_T}_steps500_S32_BFGS"                           # shared-flow F-VI, step B: warm-started sweeps along the path
FLOW_TAG = "w3"                          # short name of T in the names of the shared-flow encoders (w3: weight 3 in step A)

# A-VI encoders on the path (frozen decoder): one per architecture and seed
ARCHS = [[100], [300], [100, 100], [200, 200], [300, 300], [100, 100, 100], [200, 200, 200],
         [300, 300, 300], [400, 400, 400], [500, 500, 500], [600, 600, 600]]
ARCHS_FFG_ONLY = [[350, 350, 350]]       # trained in the FFG family only, used by amortization_vs_kappa.py
SEEDS = list(range(6))


def enc_name(data, family, hidden, seed, finetuned=False, flow_tag=FLOW_TAG, act="tanh"):
    """Name of an encoder trained by training_AVI.py. finetuned: started from an encoder trained on MNIST."""
    family_tag = family if family == "ffg" else f"sharedflow-{flow_tag}"
    init_tag = "_ft" if finetuned else ""
    return f"enc_{data}_{family_tag}_h{'-'.join(map(str, hidden))}_{act}{init_tag}_dec-{VAE}_seed{seed}"
