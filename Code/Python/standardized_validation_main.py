import os
import pandas as pd
import logging
from pathlib import Path
import pickle


from standardized_validation_get_drug_response import load_response_data
from standardized_validation_load_rnaseq import Load_rnaseq_for_setup, normalize_single_dataset
from standardized_validation_run_model_predictions import generate_STAMP_predictions_for_setup

# Configure logging- warning, error, info, critical messages will be printed in this format
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('Standardized-Validation-Main')

# Path definitions
# Set base directory to the project root (2 folders above location of this file ./Code/Python/this_file)
BASE_DIR = str(Path(__file__).resolve().parents[2])

# Path definitions for output
OUTPUT_DIR = os.path.join(BASE_DIR, "Data_generated")
RESPONSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Standardized_validation_drug_response_tables")
RNASEQ_NORM_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Standardized_validation_RNASEQ_normalized")
# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESPONSE_OUTPUT_DIR, exist_ok=True)

if __name__ == "__main__":

    ###### Meta variables for the analysis   ######

    # Save CSV files for drug response loaded?
    save_drug_response_to_csv = True

    # Whether to generate STAMP predictions
    run_STAMP_predictions = False

    ###########################################################
    ######## 1. Get drug response data from sources ##########
    #########################################################

    ''' Get drug response data for setup 1, 2 and 3 '''

    ### Setup 1 : Sorafenib in LIHC
    print("\nSetup 1 : Sorafenib in LIHC \n")
    # load response data
    setup1_clinical_data_responses, setup1_cell_line_data_responses = load_response_data("Sorafenib", "LIHC")
    # drop duplicates
    setup1_clinical_data_responses["RESPONSE"] = setup1_clinical_data_responses["RESPONSE"].replace(
        {"Response": "Responder", "Non_response": "Non-responder"})
    setup1_clinical_data_responses = setup1_clinical_data_responses.drop_duplicates(subset=['SAMPLE_ID', 'DRUG_NAME'],
                                                                                    keep='first')
    setup1_clinical_data_responses = setup1_clinical_data_responses.drop_duplicates(subset=['SAMPLE_ID', 'RESPONSE'],
                                                                                    keep='first')

    if save_drug_response_to_csv:
        # save to csv
        setup1_clinical_data_responses.to_csv(RESPONSE_OUTPUT_DIR + "/Setup_1_Clinical_data_responses.csv", index=False)
        setup1_cell_line_data_responses.to_csv(RESPONSE_OUTPUT_DIR + "/Setup_1_Cell_line_data_responses.csv",
                                               index=False)

    ### Setup 2 : Her2 in BRCA
    print("\nSetup 2 : Her2 in BRCA \n")

    # Initialize lists to store responses
    her2_clinical_data_responses = []
    her2_cell_line_data_responses = []

    # List of Her2 drugs to process
    her2_drugs = ["Trastuzumab", "Lapatinib", "Afatinib", "Neratinib",
                  "Erlotinib"]  # look into these in cell lines? "Poziotinib", "pyrotinib", "Tucatinib"

    # Load drug response of clinical and cell line data sources for all Her2 drugs
    for her2_drug in her2_drugs:
        her2_drug_clinical_data_responses, her2_drug_cell_line_data_responses = load_response_data(her2_drug, "BRCA")
        her2_clinical_data_responses.append(her2_drug_clinical_data_responses)
        her2_cell_line_data_responses.append(her2_drug_cell_line_data_responses)

    valid_her2_clinical_data_responses = [df for df in her2_clinical_data_responses if df is not None]
    setup2_clinical_data_responses = pd.concat(valid_her2_clinical_data_responses)
    setup2_clinical_data_responses["RESPONSE"] = setup2_clinical_data_responses["RESPONSE"].replace(
        {"Response": "Responder", "Non_response": "Non-responder"})
    setup2_clinical_data_responses = setup2_clinical_data_responses.drop_duplicates(subset=['SAMPLE_ID', 'DRUG_NAME'],
                                                                                    keep='first')
    setup2_clinical_data_responses = setup2_clinical_data_responses.drop_duplicates(subset=['SAMPLE_ID', 'RESPONSE'],
                                                                                    keep='first')

    valid_her2_cell_line_data_responses = [df for df in her2_cell_line_data_responses if df is not None]
    setup2_cell_line_data_responses = pd.concat(valid_her2_cell_line_data_responses)
    setup2_cell_line_data_responses = setup2_cell_line_data_responses.drop_duplicates(subset=['SAMPLE_ID', 'DRUG_NAME'],
                                                                                      keep='first')

    # print("*** SUMMARY: *** \n Setup 2 has " + str(len(setup2_cell_line_data_responses)) +
    # " cell line samples\n " + " Setup2 has " + str(len(setup2_clinical_data_responses)) + )

    if save_drug_response_to_csv:
        # Save the valid responses to CSV files
        setup2_clinical_data_responses.to_csv(RESPONSE_OUTPUT_DIR + "/Setup_2_Clinical_data_responses.csv", index=False)
        setup2_cell_line_data_responses.to_csv(RESPONSE_OUTPUT_DIR + "/Setup_2_Cell_line_data_responses.csv",
                                               index=False)

    ### Setup 3 : Immune Checkpoint Inhibitors (ICI):
    ###             Anti-PD1/PD-L1 in BRCA

    print("\nSetup 3 : ICI in BRCA \n")

    # Initialize lists to store responses
    ICI_clinical_data_responses = []
    ICI_cell_line_data_responses = []

    # List of ICI drugs to process
    ICI_drugs = ["Pembrolizumab", "Durvalumab", "Atezolizumab", "Nivolumab"]

    # Load drug response of clinical and cell line data sources for all ICI drugs
    for ICI_drug in ICI_drugs:
        ICI_drug_clinical_data_responses, ICI_drug_cell_line_data_responses = load_response_data(ICI_drug, "BRCA")
        ICI_clinical_data_responses.append(ICI_drug_clinical_data_responses)
        ICI_cell_line_data_responses.append(ICI_drug_cell_line_data_responses)

    valid_ICI_clinical_data_responses = [df for df in ICI_clinical_data_responses if df is not None]
    setup3_clinical_data_responses = pd.concat(valid_ICI_clinical_data_responses)

    # Remove duplicates
    setup3_clinical_duplicates = setup3_clinical_data_responses[
        setup3_clinical_data_responses['SAMPLE_ID'].duplicated()]
    setup3_clinical_num_duplicates = len(setup3_clinical_duplicates)
    if setup3_clinical_num_duplicates > 0:
        print(f"Removing {setup3_clinical_num_duplicates} rows with duplicated SAMPLE_IDs in clinical data")
        # Drop duplicates
        setup3_clinical_data_responses["RESPONSE"] = setup3_clinical_data_responses["RESPONSE"].replace(
            {"Response": "Responder", "Non_response": "Non-responder"})
        setup3_clinical_data_responses = setup3_clinical_data_responses.drop_duplicates(
            subset=['SAMPLE_ID', 'DRUG_NAME'], keep='first')
        setup3_clinical_data_responses = setup3_clinical_data_responses.drop_duplicates(
            subset=['SAMPLE_ID', 'RESPONSE'], keep='first')
    else:
        print("No duplicates found in SAMPLE_ID column in clinical data")

    valid_ICI_cell_line_data_responses = [df for df in ICI_cell_line_data_responses if df is not None]
    if len(valid_ICI_cell_line_data_responses) != 0:
        setup3_cell_line_data_responses = pd.concat(valid_ICI_cell_line_data_responses)
        # Remove duplicates
        setup3_cell_line_duplicates = setup3_cell_line_data_responses[
            setup3_cell_line_data_responses['SAMPLE_ID', 'DRUG_NAME'].duplicated()]
        setup3_cell_line_num_duplicates = len(setup3_cell_line_duplicates)
        if setup3_cell_line_num_duplicates > 0:
            print(
                f"Removing {setup3_cell_line_num_duplicates} rows with duplicated SAMPLE_IDs & DRUG_NAME in cell line data")
            # Drop duplicates
            setup3_cell_line_data_responses = setup3_cell_line_data_responses.drop_duplicates(
                subset=['SAMPLE_ID', 'DRUG_NAME'], keep='first')
        else:
            print("No duplicates found in SAMPLE_ID & DRUG_NAME column in cell line data")
    else:
        print("No cell line data for setup3.")

    if save_drug_response_to_csv:
        # Save the valid responses to CSV files
        setup3_clinical_data_responses.to_csv(RESPONSE_OUTPUT_DIR + "/Setup_3_Clinical_data_responses.csv", index=False)
        # setup3_cell_line_data_responses.to_csv(RESPONSE_OUTPUT_DIR + "/Setup_3_Cell_line_data_responses.csv", index=False)

    ###############################################################
    ######### 2. Load RNA-Seq data from sources ###################
    ###############################################################

    # ----- Load RNA-seq dictionaries for each experimental setup -----
    # This only loades rows that have clinical data available from step 1.
    setup1_cell_line_data_sources, setup1_clinical_data_sources = Load_rnaseq_for_setup(1)
    setup2_cell_line_data_sources, setup2_clinical_data_sources = Load_rnaseq_for_setup(2)
    setup3_cell_line_data_sources, setup3_clinical_data_sources = Load_rnaseq_for_setup(3)

    ###############################################################
    ######### 3. Parse & generate model/s predictions #############
    ###############################################################

    setup_sources = {
        'setup1_cell_line': setup1_cell_line_data_sources,
        'setup1_clinical': setup1_clinical_data_sources,
        'setup2_cell_line': setup2_cell_line_data_sources,
        'setup2_clinical': setup2_clinical_data_sources,
        'setup3_cell_line': setup3_cell_line_data_sources,
        'setup3_clinical': setup3_clinical_data_sources
    }


    normalized_sources = {}
    for source_key, source_dict in setup_sources.items():
        normalized_sources[source_key] = {}
        print(f"\n=== {source_key.upper()} ===")
        for dataset_name, df in source_dict.items():

            normalized_df = normalize_single_dataset(df, dataset_name)
            if normalized_df is not None:
                print(
                    f"Normalized {normalized_df.shape[0]} rows (Samples), {normalized_df.shape[1]} genes: from {dataset_name} for {source_key}")
                normalized_sources[source_key][dataset_name] = normalized_df

    # --- Save normalized_sources to disk ---

    # Save normalized_sources to a pickle file in the desired directory

    os.makedirs(RNASEQ_NORM_OUTPUT_DIR, exist_ok=True)
    norm_sources_pkl_path = os.path.join(RNASEQ_NORM_OUTPUT_DIR, "normalized_sources.pkl")

    with open(norm_sources_pkl_path, "wb") as f:
        pickle.dump(normalized_sources, f)
    print(f"normalized_sources saved to {norm_sources_pkl_path}")

    # --- To load normalized_sources from disk in a future session, use: ---
    # with open(norm_sources_pkl_path, "rb") as f:
    #     normalized_sources = pickle.load(f)
    # print(f"normalized_sources loaded from {norm_sources_pkl_path}")

    
    # Generate STAMP predictions (optional)
    if run_STAMP_predictions:

        from standardized_validation_run_model_predictions import (
            generate_STAMP_predictions_for_setup
        )
        # Prepare sources dictionary
        predictions_dict = {}
        for normalized_key, normalized_dict in normalized_sources.items():
            if normalized_key.upper() == "SETUP3_CELL_LINE":
                continue
            predictions_dict[normalized_key] = {}
            print(f"\n=== {normalized_key.upper()} ===")

            # This df should contain all the predictions of all relevant models for all samples in all DFs of the relevant setup
            predictions_df = generate_STAMP_predictions_for_setup(normalized_key, normalized_dict, save_to_csv=True)
            predictions_dict[normalized_key] = predictions_df

