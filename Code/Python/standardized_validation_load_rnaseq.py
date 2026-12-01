import os
import pandas as pd
import numpy as np
from pathlib import Path

# Set base directory to the project root (2 folders above location of this file ./Code/Python/this_file)
BASE_DIR = str(Path(__file__).resolve().parents[2])

OUTPUT_DIR = os.path.join(BASE_DIR, "Data_generated")
RESPONSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Standardized_validation_drug_response_tables")



# Define paths for data sources - you may need to adjust these based on your actual data structure
CELL_LINE_PATH = os.path.join(BASE_DIR, "Data_from_source/CCLE_GDSC_CTRP_gCSI_NCI60/")  # Adjust path as needed
GDSC_DIR = os.path.join(BASE_DIR, "Data_from_source/GDSC/")  # Adjust path as needed
ENLIGHT_DIR = os.path.join(BASE_DIR, "Data_from_source/ENLIGHT/")  # Adjust path as needed
CTRDB_DIR = os.path.join(BASE_DIR, "Data_from_source/CTRDB/")  # Adjust path as needed




def get_combined_rna_seq_data_relevant_rows(setup):
    """
    Loads rows from rnaseq_path where the processed sample ID (first two parts separated by '.')
    matches any value in response_path[response_id_col].

    Parameter:
        setup (int): Setup number.

    Returns:
        pd.DataFrame: Filtered RNA-seq dataframe.
    """
    # Check if the response file exists
    response_file_path = os.path.join(RESPONSE_OUTPUT_DIR, f'Setup_{setup}_Cell_line_data_responses.csv')
    if not os.path.isfile(response_file_path):
        print(f"Cell line Drug-response data file not found for setup {setup}. returning empty dataframe for combined rna seq data")
        return pd.DataFrame()


    # Read combined_rnaseq_data Sample column
    combined_rna_seq_data_Sample = pd.read_csv(CELL_LINE_PATH + 'combined_rnaseq_data', sep='\t', 
                                            usecols=["Sample"]).values.flatten()


    
    # Read response data sample IDs
    setup_cell_line_sample_id = pd.read_csv(
        response_file_path,
        usecols=["SAMPLE_ID"]
    ).values.flatten()
    

    # This works for combined cell line data.
    # Process to allow cell line rna sample in the ID format of response data
    processed_samples = np.array([
        '.'.join(sample.split('.')[:2]) for sample in combined_rna_seq_data_Sample
    ])

    # Create a boolean mask: True if processed sample is in setup_cell_line_sample_id
    mask = np.isin(processed_samples, setup_cell_line_sample_id)

    # Indices to skip (add 1 to account for header row)
    rows_to_skip = np.where(~mask)[0] + 1

    # Now load the full dataframe, skipping the rows you don't want
    filtered_df = pd.read_csv(
        CELL_LINE_PATH + 'combined_rnaseq_data',
        sep='\t',
        skiprows=rows_to_skip
    )
    print(f"Loaded {filtered_df.shape[0]} rows (Samples) from combined_rnaseq_data for setup {setup}")

    # Create the new SAMPLE_ID column by joining the first two parts split by '.'
    filtered_df['SAMPLE_ID'] = filtered_df['Sample'].apply(lambda x: '.'.join(str(x).split('.')[:2]))

    # Drop the old 'Sample' column
    filtered_df = filtered_df.drop(columns=['Sample'])
    # Define SAMPLE_ID as the first column:
    cols = ['SAMPLE_ID'] + [col for col in filtered_df.columns if col != 'SAMPLE_ID']
    filtered_df = filtered_df[cols]

    return filtered_df

def get_gdsc2_rna_seq_data_relevant_rows(setup):
    '''
    Get GDSC2 rna seq data (only relevant rows) for a given setup 
    - use CELL_LINE_NAME as SAMPLE_ID.
    - HUGO symbols as column names (rna data transposed)
    Args:
        setup (int): Setup number.

    Returns:
        pd.DataFrame: GDSC2 rna seq data.
    '''
    # Setup response data
    # Check if the response file exists
    response_file_path = os.path.join(RESPONSE_OUTPUT_DIR, f'Setup_{setup}_Cell_line_data_responses.csv')
    if not os.path.isfile(response_file_path):
        print(f"Cell line Drug-response data file not found for setup {setup}. returning empty dataframe for GDSC2 rna seq data")
        return pd.DataFrame()

    setup_GDSC2_sample_id = pd.read_csv(response_file_path, 
                                                usecols=["DATA_SOURCE","SAMPLE_ID"])
    # Filter for GDSC2 samples and get SAMPLE_ID as vector
    setup_GDSC2_sample_id = setup_GDSC2_sample_id[setup_GDSC2_sample_id['DATA_SOURCE'] == 'GDSC2'].drop_duplicates()
    # Fit cosmic id to cell line name
    gdsc2_cell_line_names_to_cosmic_id = pd.read_csv(GDSC_DIR + '/GDSC2_fitted_dose_response_27Oct23.csv', usecols = ['CELL_LINE_NAME', 'COSMIC_ID']).drop_duplicates()
    setup_GDSC2_sample_id = setup_GDSC2_sample_id.merge(gdsc2_cell_line_names_to_cosmic_id, left_on='SAMPLE_ID', right_on='CELL_LINE_NAME', how='left')
    # Add 'DATA.' prefix to COSMIC_ID values
    setup_GDSC2_sample_id['COSMIC_ID'] = 'DATA.' + setup_GDSC2_sample_id['COSMIC_ID'].astype(str)

    # Read GDSC2 rna seq data based on cosmic id
    # Build the list of desired columns (always keep 'GENE_SYMBOLS')
    requested_cols = set(['GENE_SYMBOLS']) | set(
        setup_GDSC2_sample_id["COSMIC_ID"].dropna().astype(str)
    )

    # Read only the columns that actually exist in the file; any missing ones are silently skipped.
    gdsc2_rna_seq_data = pd.read_csv(
        os.path.join(GDSC_DIR, 'Cell_line_RMA_proc_basalExp.csv'),
        sep='\t',
        usecols=lambda col: col in requested_cols
    )
    # Transpose the dataframe
    gdsc2_rna_seq_data = gdsc2_rna_seq_data.set_index('GENE_SYMBOLS').T.reset_index()
    # Rename the index column to SAMPLE_ID
    gdsc2_rna_seq_data = gdsc2_rna_seq_data.rename(columns={'index': 'SAMPLE_ID'})

    # Map COSMIC_ID to CELL_LINE_NAME using setup_GDSC2_sample_id
    gdsc2_rna_seq_data = gdsc2_rna_seq_data.merge(
        setup_GDSC2_sample_id[['COSMIC_ID', 'CELL_LINE_NAME']], 
        left_on='SAMPLE_ID',
        right_on='COSMIC_ID',
        how='left'
    )
    print(f"Loaded {gdsc2_rna_seq_data.shape[0]} rows (Samples) from GDSC2 rna seq data for setup {setup}")

    # Replace SAMPLE_ID with CELL_LINE_NAME and drop COSMIC_ID column
    gdsc2_rna_seq_data['SAMPLE_ID'] = gdsc2_rna_seq_data['CELL_LINE_NAME']
    gdsc2_rna_seq_data = gdsc2_rna_seq_data.drop(columns=['CELL_LINE_NAME', 'COSMIC_ID'])
    return gdsc2_rna_seq_data


def get_enlight_rna_seq_data(setup):
    ''' 
    Get ENLIGHT rna seq data for a given setup.
    Args:
        setup (int): Setup number.

    Returns:
        a dictionary with drug name as keys and dataframes (could be multiple) as values
    '''
    if setup == 1:
        cancer_type = "LIHC"
        drug_names = ["sorafenib"]
    elif setup == 2:
        cancer_type = "BRCA"
        drug_names = ["Trastuzumab", "Lapatinib"]
    elif setup == 3:
        cancer_type = "BRCA"
        drug_names = ["durvalumab"]


    # Load ENLIGHT files (could be multiple)
    ENLIGHT_dirs = os.listdir(ENLIGHT_DIR)
    ENLIGHT_dirs = [f for f in ENLIGHT_dirs if cancer_type.lower() in f.lower() and any(drug.lower() in f.lower() for drug in drug_names)]

    ENLIGHT_dfs_dict = {}
    for ENLIGHT_dir in ENLIGHT_dirs:
        for ENLIGHT_file in os.listdir(os.path.join(ENLIGHT_DIR, ENLIGHT_dir)):
            ENLIGHT_df = (
                pd.read_csv(os.path.join(ENLIGHT_DIR, ENLIGHT_dir, ENLIGHT_file), sep=',')
                .set_index('index')   # genes as index
                .T                            # transpose -> samples become rows
            )
            
            ENLIGHT_df.index.name = 'SAMPLE_ID'  # rows indexed by SAMPLE_ID
            drug_name = "ENLIGHT_" + ENLIGHT_file.replace('.csv', '')  # Get all text except .csv
            ENLIGHT_dfs_dict[drug_name] = ENLIGHT_df
            print(f"Loaded {ENLIGHT_df.shape[0]} rows (Samples) from ENLIGHT rna seq data for {drug_name}")
    # Keep original ENLIGHT_dfs list intact

    # return the dictionary with drug name as keys and dataframes as values
    return ENLIGHT_dfs_dict

def get_ctrdb_rna_seq_data(setup):
    ''' 
    Get CTR-DB rna seq data for a given setup.
    Args:
        setup (int): Setup number.

    Returns:
        a dictionary with drug name as keys and dataframes (could be multiple) as values
    '''

    if setup == 1:
        cancer_type = "LIHC"
        drug_names = ["Sorafenib"]
    elif setup == 2:
        cancer_type = "BRCA"
        drug_names = ["Trastuzumab", "Neratinib"]
    elif setup == 3:
        cancer_type = "BRCA"
        drug_names = ["Durvalumab", "Pembrolizumab"]


    # Load ENLIGHT files (could be multiple)
    CTRDB_dirs = os.listdir(CTRDB_DIR)
    CTRDB_dirs = [f for f in CTRDB_dirs if cancer_type.lower() in f.lower() and any(drug.lower() in f.lower() for drug in drug_names)]

    CTRDB_dfs_dict = {}
    for CTRDB_dir in CTRDB_dirs:
        CTRDB_file = "matrix_.csv"
        CTRDB_df = pd.read_csv(os.path.join(CTRDB_DIR, CTRDB_dir, CTRDB_file), sep=',').set_index('Unnamed: 0').T
        CTRDB_df.index.name = 'SAMPLE_ID'  # rows indexed by SAMPLE_ID
        CTRDB_df.columns.name = 'GENE_SYMBOLS'  # columns indexed by GENE_SYMBOLS

        # Dir name is data source specific and would be used as key
        data_source_specific = "CTRDB_" + CTRDB_dir 
        CTRDB_dfs_dict[data_source_specific] = CTRDB_df
        print(f"Loaded {CTRDB_df.shape[0]} rows (Samples) from CTRDB rna seq data for {data_source_specific}")
    return CTRDB_dfs_dict


def Load_rnaseq_for_setup(setup):
    '''
    Load and parse RNA data for a given setup.
    Args:
        setup (int): Setup number.


    Returns:
        cell_line_data_sources: Dictionary of cell line rnaseq datasets (combined cell lines, GDSC2)
        clinical_data_sources: Dictionary of clinical rnaseq datasets (from both ENLIGHT and CTR-DB)
    '''
    ### Stage 1: read rnaseq from all sources with relevant rows only ###
    # Read rna seq data for combined cell lines (only relevant rows)
    # Returns 1 dataframe
    combined_rna_seq_data = get_combined_rna_seq_data_relevant_rows(setup)

    # Read rna seq data for GDSC2
    # Returns 1 dataframe
    gdsc2_rna_seq_data = get_gdsc2_rna_seq_data_relevant_rows(setup)

    # ENLIGHT
    # returns a dictionary with drug name as keys and dataframes (could be multiple) as values
    enlight_rna_seq_dict = get_enlight_rna_seq_data(setup)
    
    # CTR-DB
    # returns a dictionary with data source specific as keys and dataframes (could be multiple) as values
    ctrdb_rna_seq_dict = get_ctrdb_rna_seq_data(setup)


    # Combine cell line data to a list of dataframes
    # Combine cell line data sources into a list
    cell_line_data_sources = {}
    
    # Add combined cell line data if available
    if combined_rna_seq_data is not None:
        cell_line_data_sources["combined_cell_lines"] = combined_rna_seq_data
    # Add GDSC2 data if available  
    if gdsc2_rna_seq_data is not None:
        cell_line_data_sources["GDSC2"] = gdsc2_rna_seq_data

    # Merge ENLIGHT and CTR-DB dictionaries into a single dictionary containing all clinical data sources
    clinical_data_sources = {}
    
    # Add ENLIGHT data if available
    if enlight_rna_seq_dict:
        clinical_data_sources.update(enlight_rna_seq_dict)
        
    # Add CTR-DB data if available
    if ctrdb_rna_seq_dict:
        clinical_data_sources.update(ctrdb_rna_seq_dict)
    
    return cell_line_data_sources, clinical_data_sources




def normalize_single_dataset(df, dataset_name):
    '''
        NOTE: IF NEW DATASETS ARE ADDED,  DEFINE THEIR NORMALIZATION STRATEGY!
        input: df, dataset_name (coming from dictionary of datasets)
        
        Normalizes based on pre-selected strategy for each dataset.
        either: TPM-like, log2(x+1) and z-score OR log2(x+1) and z-score OR only z-score.

        output: dataframe in its normalized form


        Parsing plan for each dataset:
        Z score only (already log range):  
                combined_cell_lines, GDSC, CTRDB_ISPY2 (all)
        Log and than Z score: 
                ENLIGHT_sorafenib, ENLIGHT_trastuzumab 1-4, 
                ENLIGHT_Lapatinib, ENLIGHT_Anti-PD1_4, 
        TPM-like, than log, than z-score (raw count data):
                ENLIGHT_Trastuzumab_5, CTRDB_TCGA_LIHC_Sorafenib, 
                CTRDB_BRCA_Durvalumab, CTRDB_Triple_negative_BRCA_Pembrolizumab

        
    '''
    if df is None or df.empty:
        return None
        
    # Get gene columns (exclude SAMPLE_ID if it's a column)
    gene_cols = [col for col in df.columns if col != 'SAMPLE_ID'] if 'SAMPLE_ID' in df.columns else list(df.columns)
    # Filter out NaN column names
    gene_cols = [col for col in gene_cols if pd.notna(col) and col != '']

    if len(gene_cols) == 0:
        return None
        
    df_norm = df.copy()
    # If any NaN values are present in df_norm, set them to 0
    df_norm = df_norm.fillna(0)
    print("FILLED NAs")
    
    # Determine normalization strategy based on dataset name
    if any(x in dataset_name.lower() for x in ['combined_cell_lines', 'gdsc', 'ctrdb_ispy2']):
        # Z-score only (already in good range)
        print(f"{dataset_name}: Z-score only")
        for col in gene_cols:
            if df_norm[col].std() > 0:
                df_norm[col] = (df_norm[col] - df_norm[col].mean()) / df_norm[col].std()
            else:
                df_norm[col] = 0
    elif any(x in dataset_name.lower() for x in ['enlight_trastuzumab_5', 'ctrdb_tcga_lihc_sorafenib', 'ctrdb_brca_durvalumab', 'ctrdb_triple_negative_brca_pembrolizumab']):
        # TPM-like conversion, then log, then Z-score (raw count data)
        print(f"{dataset_name}: TPM-like -> Log2(x+1) -> Z-score")
        # Convert to TPM-like (sum to 1M reads per sample)
        df_norm[gene_cols] = df_norm[gene_cols].div(df_norm[gene_cols].sum(axis=1), axis=0) * 1e6
        df_norm[gene_cols] = np.log2(df_norm[gene_cols] + 1)
        for col in gene_cols:
            if df_norm[col].std() > 0:
                df_norm[col] = (df_norm[col] - df_norm[col].mean()) / df_norm[col].std()
            else:
                df_norm[col] = 0        
    elif any(x in dataset_name.lower() for x in ['enlight_sorafenib', 'enlight_trastuzumab', 'enlight_lapatinib', 'enlight_anti-pd1']):
        # Log then Z-score (TPM-like data)
        print(f"{dataset_name}: Log2(x+1) then Z-score")
        df_norm[gene_cols] = np.log2(df_norm[gene_cols] + 1)
        for col in gene_cols:
            if df_norm[col].std() > 0:
                df_norm[col] = (df_norm[col] - df_norm[col].mean()) / df_norm[col].std()
            else:
                df_norm[col] = 0
    else:
        # Default: log then Z-score
        print(f"{dataset_name}: Default (Log2(x+1) then Z-score)")
        df_norm[gene_cols] = np.log2(df_norm[gene_cols] + 1)
        for col in gene_cols:
            if df_norm[col].std() > 0:
                df_norm[col] = (df_norm[col] - df_norm[col].mean()) / df_norm[col].std()
            else:
                df_norm[col] = 0
                
    return df_norm
