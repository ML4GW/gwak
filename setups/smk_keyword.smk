projects = [
    "data",
    "train",
    "deploy"
]

ifo_modes = [
    'H', 'L', 'V', 'K',
    'HL', 'HV', 'HK', 'LV', 'LK', 'VK',
    'HLV', 'HLK', 'HVK', 'LVK', 
    'HLVK'
]

ifos_to_ifo_num = {
    ifo : len(ifo) for ifo in ifo_modes
}

ana_ver_to_path = {
    "gwak_pseudo": "pseudo_dataset",
    "O4a_gwak": "O4a_cat1_background",
    "O4b_gwak": "O4b_cat1_background",
    "O4c_gwak": "O4c_cat1_background",
    "O4b_gwak_cat1": "O4_MDC_background", # Have omicron file
    "O4b_gwak_cat1-chunked": "O4_MDC_background_snr-g10_16sec_psd", # Have omicron file
    "O4b_gwak_cat12": "BBC_AnalysisReady_Cat12-katya",
}



ana_ver_to_seg_config = {
    "gwak_pseudo": "o4.strain.test",
    # "O4a_gwak": "O4a_cat1_background",
    "O4b_gwak": "o4b.cat1-full_strain",
    # "O4c_gwak": "O4c_cat1_background",
    # "O4b_gwak_cat1": "O4_MDC_background", # Have omicron file
    # "O4b_gwak_cat1-chunked": "O4_MDC_background_snr-g10_16sec_psd", # Have omicron file
    # "O4b_gwak_cat12": "BBC_AnalysisReady_Cat12-katya",
}

data_ver_to_path = {
    "pseudo": "pseudo_dataset",
    "O4a": "O4a_cat1_background",
    "O4b": "O4b_cat1_background",
    "O4c": "O4c_cat1_background",
    "O4b_cat1": "O4_MDC_background", # Have omicron file
    "O4b_cat1-chunked": "O4_MDC_background-chunked",
    "O4b_cat1-loud_glitch": "O4_MDC_background_snr-g10",
    "O4b_cat1-loud_g-16_psd": "O4_MDC_background_snr-g10_16sec_psd",
    "O4b_cat12": "BBC_AnalysisReady_Cat12",
    "O4b_cat12-katya": "BBC_AnalysisReady_Cat12-katya"
}

runs_to_TS = {
    'background': 0, 'test_run': 1, 'one_day': 86400, 
    'one_month': 2678400, 'one_year': 31557600, 
    'one_decade': 315576000, 'one_centure': 3155760000,
    'bbc-short-0': 0, 'bbc-short-1': 0, 
    'injections': 0
}
