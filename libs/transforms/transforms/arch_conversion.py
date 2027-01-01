def cohmode_to_dim(feature_mode):

    feature_mode_to_dim_dict = {
        "muted": 0,
        "real": 1,
        "abs": 1,
        "random": 1,
        "half": 1,
        "random2": 2,
        "real_imag": 2,
        "corr15": 15,
        "corr21": 21,
        "selected-9": 9,
        "selected-8": 8,
        "SupCon_TF_gwak": 64,
        "StratRes_TF_gwak": 128,
        "SupCon_TF_study": 64,
        "CurRes_TF_study": 128,
    }

    return feature_mode_to_dim_dict[feature_mode]

def get_column_indices(feature_mode):
    feature_mode_to_column = {
        "corr21": list(range(21)),
        "corr15": list(range(15)),
        "selected-9": [*range(8), 10],
        "selected-8": [*range(4), *range(5, 8), 10]
    }

    return feature_mode_to_column[feature_mode]
