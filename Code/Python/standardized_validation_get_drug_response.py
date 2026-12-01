

import os
import pandas as pd
import numpy as np
import logging
from pathlib import Path


# Import pipeline modules
from model_comparison_pipeline import ModelEvaluator, CCLEParser


# Configure logging- warning, error, info, critical messages will be printed in this format
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')



# Path definitions
# Set base directory to the project root (2 folders above location of this file ./Code/Python/this_file)
BASE_DIR = str(Path(__file__).resolve().parents[2])

OUTPUT_DIR = os.path.join(BASE_DIR, "Data_generated")
RESPONSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Standardized_validation_drug_response_tables")
# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)


DATA_DIR = os.path.join(BASE_DIR, "Data_from_source")
CELL_LINE_PATH = DATA_DIR + "/CCLE_GDSC_CTRP_gCSI_NCI60/"
GDSC_DIR = os.path.join(DATA_DIR, "GDSC")
ENLIGHT_DIR = os.path.join(DATA_DIR, "ENLIGHT")
CTRDB_DIR = os.path.join(DATA_DIR, "CTRDB")



def get_cell_line_data_drug_IDs(cell_line_drugs_info, drug_name):
    """
    cell_line_combined data: Get drug IDs based on name of the drug.
    
    Args:
        search_words (str or list): Word(s) to search for in TUMOR_TYPE column
        cell_line_drugs_info df

    Returns:
        Series: ANL_ID values for matching rows
    """
    drug_rows = cell_line_drugs_info[cell_line_drugs_info['NAME'].str.contains(drug_name, case=False)]
    if drug_rows.empty:
        return None
    else:
        return drug_rows['ID'].values

def get_cell_line_data_tumor_type_ids(cell_line_meta_data, search_words):
    """
    Get tumor type ids (ANL_ID column) of cell_line_meta_data 
    where TUMOR_TYPE contains any of the search words.
    
    Args:
        search_words (str or list): Word(s) to search for in TUMOR_TYPE column
        cell_line_meta_data df

    Returns:
        Series: ANL_ID values for matching rows
    """
    # Convert single word to list
    if isinstance(search_words, str):
        search_words = [search_words]
    
    # Create regex pattern from search words
    pattern = '|'.join(search_words)
    
    # Find matching rows and get their ANL_IDs
    matching_id_rows = cell_line_meta_data[
        cell_line_meta_data['TUMOR_TYPE'].str.contains(pattern, case=False, na=False)
    ]
    
    return matching_id_rows['ANL_ID']

def load_response_data_combined_cell_line_data(drug, cancer_type):
    """
    Load drug response data from combined cell line data source of:
    - GDSC1 
    - CTRP 
    - CCLE (PRISM?) 
    - gCSI
    - NCI-60
    Returns:
        dataframe of relevant cell lines from these data sources, with drug response data (IC50, AUC, EC50)
    """

    
    cell_line_response_data = pd.read_csv(CELL_LINE_PATH + "combined_single_response_agg", sep='\t')
    cell_line_drugs_info = pd.read_csv(CELL_LINE_PATH + "drug_info", sep='\t')   
    cell_line_meta_data = pd.read_csv(CELL_LINE_PATH + "cl_metadata", sep='\t') 
    

    # get tumor type ids for specific setup
    if cancer_type == "LIHC":
        tumor_type_words = ['LIVER', 'HEPATO']
    else: 
        if cancer_type == "BRCA":
            tumor_type_words = ['BREAST']
        else:
            raise ValueError(f"Cancer type {cancer_type} not in current list of analyzed setups")


    # get the tumor type ids using metadata files
    cell_line_data_tumor_type_ids = get_cell_line_data_tumor_type_ids(cell_line_meta_data, tumor_type_words)
    # get the drug ids using metadata files
    cell_line_data_drug_IDs = get_cell_line_data_drug_IDs(cell_line_drugs_info, drug)
    if cell_line_data_drug_IDs is not None:
        ### subset response data using drug + tumor type ids
        # Drug
        cell_line_data_for_drug = cell_line_response_data[cell_line_response_data['DRUG'].isin(cell_line_data_drug_IDs)]
        # Tumor type
        cell_line_data_for_drug_and_tumor_type = cell_line_data_for_drug[cell_line_data_for_drug['CELL'].isin(cell_line_data_tumor_type_ids)]
        
        # rename, add and reorder columns for consistency
        cell_line_data_for_drug_and_tumor_type = cell_line_data_for_drug_and_tumor_type[[
            'SOURCE', 'CELL', 'DRUG', 'AUC', 'IC50', 'EC50'
        ]].rename(columns={
            'SOURCE': 'DATA_SOURCE',
            'CELL': 'SAMPLE_ID',
            'DRUG': 'DRUG_NAME'
        })
        cell_line_data_for_drug_and_tumor_type['DATA_TYPE'] = 'CELL_LINE'
        cell_line_data_for_drug_and_tumor_type['DRUG_NAME'] = drug
        cell_line_data_for_drug_and_tumor_type['TUMOR_TYPE'] = cancer_type
        cell_line_data_for_drug_and_tumor_type = cell_line_data_for_drug_and_tumor_type[[
        'DATA_TYPE',
        'DATA_SOURCE',
        'TUMOR_TYPE',
        'DRUG_NAME',
        'SAMPLE_ID',
        'AUC',
        'IC50',
        'EC50'
        ]]
    else:
        return None
    return cell_line_data_for_drug_and_tumor_type

def load_response_data_gdsc2(drug, cancer_type):
    """
    Load drug response data from GDSC2 for specific tumor type and drug.
    """
    gdsc2_file = os.path.join(GDSC_DIR, "GDSC2_fitted_dose_response_27Oct23.csv")
    
    gdsc2_data = pd.read_csv(gdsc2_file)

    # filter for specific tumor type and drug
    gdsc2_data_for_drug_and_tumor_type = gdsc2_data[
        (gdsc2_data['TCGA_DESC'] == cancer_type) & 
        (gdsc2_data['DRUG_NAME'].str.contains(drug, case=False))
    ]

    # if no data is found, return None
    if gdsc2_data_for_drug_and_tumor_type.empty:
        return None

    # rename, add and reorder columns for consistency
    gdsc2_data_for_drug_and_tumor_type = gdsc2_data_for_drug_and_tumor_type[['DATASET', 'CELL_LINE_NAME', 'DRUG_NAME', 'AUC', 'LN_IC50']].rename(columns={
        'DATASET': 'DATA_SOURCE',
        'CELL_LINE_NAME': 'SAMPLE_ID',
        'LN_IC50': 'IC50'
    })
    gdsc2_data_for_drug_and_tumor_type['DATA_TYPE'] = 'CELL_LINE'
    gdsc2_data_for_drug_and_tumor_type['EC50'] = np.nan
    gdsc2_data_for_drug_and_tumor_type['TUMOR_TYPE'] = cancer_type
    gdsc2_data_for_drug_and_tumor_type = gdsc2_data_for_drug_and_tumor_type[[
    'DATA_TYPE',
    'DATA_SOURCE',
    'TUMOR_TYPE',
    'DRUG_NAME',
    'SAMPLE_ID',
    'AUC',
    'IC50',
    'EC50'
    ]]
    
    return gdsc2_data_for_drug_and_tumor_type

def load_enlight_response(drug, cancer_type):
    """
    Load drug response data from ENLIGHT for specific tumor type and drug.
    """
    enlight_file = os.path.join(ENLIGHT_DIR, "Enlight_drug_response_classification.csv")
    enlight_data = pd.read_csv(enlight_file)
    if drug == "Sorafenib" and cancer_type == "LIHC":
        dataset = ["Sorafenib"]
    else:
        if drug == "Durvalumab" and cancer_type == "BRCA":
            dataset = ["Anti-PD1_4"]
        else:
            dataset = enlight_data[enlight_data['Dataset'].str.contains(drug, case=False)]['Dataset'].unique()
    
    # if no dataset is found, return None
    if len(dataset) == 0:
        return None
    
    # rename, add and reorder columns for consistency
    enlight_data_for_drug_and_tumor_type = enlight_data[
        (enlight_data['Dataset'].isin(dataset))
    ].rename(columns={
        'Sample ID': 'SAMPLE_ID',
        'Dataset': 'DATA_SOURCE_SPECIFIC',
        'Response': 'RESPONSE'
    })
    enlight_data_for_drug_and_tumor_type['DATA_TYPE'] = 'CLINICAL'
    enlight_data_for_drug_and_tumor_type['DATA_SOURCE'] = 'ENLIGHT'
    enlight_data_for_drug_and_tumor_type['TUMOR_TYPE'] = cancer_type
    enlight_data_for_drug_and_tumor_type['DRUG_NAME'] = drug
    enlight_data_for_drug_and_tumor_type['ORIGINAL_RESPONSE'] = np.nan
    enlight_data_for_drug_and_tumor_type = enlight_data_for_drug_and_tumor_type[[
    'DATA_TYPE',
    'DATA_SOURCE',
    'DATA_SOURCE_SPECIFIC',
    'TUMOR_TYPE',
    'DRUG_NAME',
    'SAMPLE_ID',
    'RESPONSE',
    'ORIGINAL_RESPONSE'
    ]]
    
    return enlight_data_for_drug_and_tumor_type

def load_ctrdb_response(drug, cancer_type):
    """
    Load drug response data from CTRDB for specific tumor type and drug.
    """

    # Find the folder containing both drug and cancer_type in its name
    matching_folders = [f for f in os.listdir(CTRDB_DIR) 
                        if os.path.isdir(os.path.join(CTRDB_DIR, f)) 
                        and drug.lower() in f.lower() 
                        and cancer_type.lower() in f.lower()]
    
    # if no matching folder is found, return None
    if len(matching_folders) == 0:
        return None
    
    # Initialize list to store data from each folder
    all_ctrdb_data = []

    # Process each matching folder
    for folder in matching_folders:
        ctrdb_file = os.path.join(CTRDB_DIR, folder, 'cli.inf_.csv')
        if os.path.exists(ctrdb_file):
            # Read and process data from this folder
            folder_data = pd.read_csv(ctrdb_file)
            
            # rename, add and reorder columns for consistency   
            folder_data.rename(columns={
                'Sample_id': 'SAMPLE_ID',
                'Original_response': 'ORIGINAL_RESPONSE',
                'Response': 'RESPONSE'
            }, inplace=True)
            
            folder_data['DATA_TYPE'] = 'CLINICAL'
            folder_data['DATA_SOURCE'] = 'CTRDB'
            folder_data['DATA_SOURCE_SPECIFIC'] = folder
            folder_data['TUMOR_TYPE'] = cancer_type
            folder_data['DRUG_NAME'] = drug
            
            # Select and reorder columns
            folder_data = folder_data[[
                'DATA_TYPE',
                'DATA_SOURCE',
                'DATA_SOURCE_SPECIFIC',
                'TUMOR_TYPE',
                'DRUG_NAME',
                'SAMPLE_ID',
                'RESPONSE',
                'ORIGINAL_RESPONSE'
            ]]
            
            all_ctrdb_data.append(folder_data)
    
    # If no valid data was found, return None
    if not all_ctrdb_data:
        return None
    
    # Concatenate all data
    ctrdb_data = pd.concat(all_ctrdb_data, ignore_index=True)
    
    # Print information about the data found
    print(f"Found data in {len(matching_folders)} matching folders:")
    for folder in matching_folders:
        print(f"- {folder}")
    
    return ctrdb_data



def load_response_data(drug, cancer_type, cell_lines = True, clinical = True):
    """
    Load drug response data from all analyzed sources:
    Cell line sources:
    - GDSC1 IC50
    - GDSC2 IC50
    - CTRP AUC
    - CCLE (PRISM?) AUC
    - gCSI
    - NCI-60
    Clinical sources:
    - ENLIGHT
    - CTRDB
    Returns:
        dict: Dictionary of dataframes with drug response data
    """
    print("\nLoading drug response data for " +drug + " in " + cancer_type + 
                ". \n Cell line data included: " + str(cell_lines) + " \n Clinical data included: " + str(clinical))
    if cell_lines:
        # Read the data
        # load from combined cell line data source (5 datasets)
        print("\n Loading combined cell line data...")
        combined_cell_line_data_for_drug_and_tumor_type = load_response_data_combined_cell_line_data(drug, cancer_type)
        # load from GDSC2
        print("\n Loading GDSC2 cell line data...")
        gdsc2_data_for_drug_and_tumor_type = load_response_data_gdsc2(drug, cancer_type)

        # combine the data, check its availability of cell line data sources
        
        if (gdsc2_data_for_drug_and_tumor_type is not None) and (combined_cell_line_data_for_drug_and_tumor_type is not None):
            print("\nBoth GDSC2 and combined cell line data are available for " + drug + " in " + cancer_type)
            print("Samples from combined cell line data: " + str(len(combined_cell_line_data_for_drug_and_tumor_type)))
            print("Samples from GDSC2: " + str(len(gdsc2_data_for_drug_and_tumor_type)))
            all_cell_line_data_responses =  pd.concat([combined_cell_line_data_for_drug_and_tumor_type, gdsc2_data_for_drug_and_tumor_type])

        elif gdsc2_data_for_drug_and_tumor_type is not None:
            print("\nOnly GDSC2 cell line data is available for " + drug + " in " + cancer_type)
            print("Samples from GDSC2: " + str(len(gdsc2_data_for_drug_and_tumor_type)))
            all_cell_line_data_responses = gdsc2_data_for_drug_and_tumor_type
        elif combined_cell_line_data_for_drug_and_tumor_type is not None:
            print("\nNo GDSC2 cell line data is available for " + drug + " in " + cancer_type)
            print("Samples from combined cell line data: " + str(len(combined_cell_line_data_for_drug_and_tumor_type)))
            all_cell_line_data_responses = combined_cell_line_data_for_drug_and_tumor_type
        else:
            print("\nNo cell line data is available for " + drug + " in " + cancer_type)
            all_cell_line_data_responses = None

    if clinical:
        # Load from ENLIGHT
        print("\n Loading ENLIGHT clinical data...")
        enlight_response = load_enlight_response(drug, cancer_type)
        # Load from CTRDB
        print("\n Loading CTRDB clinical data...")
        ctrdb_response = load_ctrdb_response(drug, cancer_type)
        
        # combine the data, check availability of clinical data sources
        if (enlight_response is None) and (ctrdb_response is None):
            print("\nNo clinical data is available for " + drug + " in " + cancer_type)
            all_clinical_data_responses = None
        elif enlight_response is None:
            print("\nOnly CTRDB clinical data is available for " + drug + " in " + cancer_type)
            print("Samples from CTRDB: " + str(len(ctrdb_response)))
            all_clinical_data_responses = ctrdb_response
        elif ctrdb_response is None:
            print("\nOnly ENLIGHT clinical data is available for " + drug + " in " + cancer_type)
            print("Samples from ENLIGHT: " + str(len(enlight_response)))
            all_clinical_data_responses = enlight_response
        else:
            print("\nBoth ENLIGHT and CTRDB clinical data is available for " + drug + " in " + cancer_type)
            print("\nSamples from ENLIGHT: " + str(len(enlight_response)))
            print("Samples from CTRDB: " + str(len(ctrdb_response)))
            all_clinical_data_responses = pd.concat([enlight_response, ctrdb_response])
    return all_clinical_data_responses, all_cell_line_data_responses






