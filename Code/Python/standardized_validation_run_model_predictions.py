


import os
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
import scipy.special as special
import torch
import gc
import fnmatch
import math
import re

from data.datasets import TCGADataset
from data.gene_graphs import GeneManiaGraph, RegNetGraph, HumanNetV2Graph, \
    FunCoupGraph
from data.datasets import TCGADataset

# Import pipeline modules
# from model_comparison_pipeline import ModelEvaluator


# Path definitions
# Set base directory to the project root (2 folders above location of this file ./Code/Python/this_file)
BASE_DIR = str(Path(__file__).resolve().parents[2])


OUTPUT_DIR = os.path.join(BASE_DIR, "Data_generated")
RESPONSE_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Standardized_validation_drug_response_tables")
PREDICTIONS_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "Standardized_validation_STAMP_predictions")
# Create output directory if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)


DATA_DIR = os.path.join(BASE_DIR, "Data_from_source")
CELL_LINE_PATH = os.path.join(DATA_DIR, "CCLE_GDSC_CTRP_gCSI_NCI60")
GDSC_DIR = os.path.join(DATA_DIR, "GDSC")
ENLIGHT_DIR = os.path.join(DATA_DIR, "ENLIGHT")
CTRDB_DIR = os.path.join(DATA_DIR, "CTRDB")

STAMP_MODEL_DIR = os.path.join(BASE_DIR, "STAMP_models")


# Model configurations
def _parse_model_from_filename(filename):
    """
    Parse model metadata from filename.
    Expected patterns include for example:
      - best_model_GCN_LIHC_RTK_RAS_val_AUC_0.83.pt
      - best_model_GCN_BRCA_RTK RAS_val_AUC_0.76.pt
      - best_model_ELR_BRCA_ERBB2_first_degree_neighbors_AUC_0.98.sav
      - best_model_RF_pan_cancer_EGFR_first_degree_neighbors_AUC_0.75.sav
    """
    basename = os.path.basename(filename)
    # Try GCN
    m = re.match(r"^best_model_GCN_(?P<cancer>.+?)_(?P<gene>.+?)_val_AUC_.*\\.pt$", basename)
    if m:
        cancer = m.group("cancer")
        gene = m.group("gene")
        # Normalize a couple of known variants
        gene_norm = "RTK RAS" if gene in {"RTK_RAS", "RTK-RAS", "RTK RAS"} else gene
        return {
            "type": "GCN",
            "cancer_type": cancer,
            "gene": gene_norm
        }
    # Try ELR
    m = re.match(r"^best_model_ELR_(?P<cancer>.+?)_(?P<gene>.+?)_first_degree_neighbors_AUC_.*\\.sav$", basename)
    if m:
        cancer = m.group("cancer")
        gene = m.group("gene")
        gene_norm = "RTK RAS" if gene in {"RTK_RAS", "RTK-RAS", "RTK RAS"} else gene
        return {
            "type": "ELR",
            "cancer_type": cancer,
            "gene": gene_norm
        }
    # Try RF
    m = re.match(r"^best_model_RF_(?P<cancer>.+?)_(?P<gene>.+?)_first_degree_neighbors_AUC_.*\\.sav$", basename)
    if m:
        cancer = m.group("cancer")
        gene = m.group("gene")
        gene_norm = "RTK RAS" if gene in {"RTK_RAS", "RTK-RAS", "RTK RAS"} else gene
        return {
            "type": "RF",
            "cancer_type": cancer,
            "gene": gene_norm
        }
    return None


def _build_models_for_setup(setup_number):
    setup_dir = os.path.join(STAMP_MODEL_DIR, f"setup_{setup_number}")
    models = []
    if not os.path.isdir(setup_dir):
        return models
    for name in os.listdir(setup_dir):
        if not (name.endswith(".pt") or name.endswith(".sav")):
            continue
        model_info = _parse_model_from_filename(name)
        if model_info is None:
            continue
        full_path = os.path.join(setup_dir, name)
        model_type = model_info["type"]
        cancer = model_info["cancer_type"]
        gene = model_info["gene"]
        model_entry = {
            "name": f"{model_type}_{cancer}_{gene}",
            "path": full_path,
            "type": model_type,
            "gene": gene,
            "cancer_type": cancer
        }
        models.append(model_entry)
    return models


STAMP_MODELS_setup_1 = _build_models_for_setup(1)
STAMP_MODELS_setup_2 = _build_models_for_setup(2)
STAMP_MODELS_setup_3 = _build_models_for_setup(3)

# returns model of model_type, for cancer_type & gene combination
def load_STAMP_model(model_type, cancer_type, gene, model_path):
    if model_type == "GCN":
        return torch.load(model_path)
    else:
        with open(model_path[0], 'rb') as file:
            Classical_model = pickle.load(file)
        return Classical_model

# subfunction for load_model
# return 'result' containing file name (should be only one) in 'path' with 'pattern' in them
def find(pattern, path):
    result = []
    for root, dirs, files in os.walk(path):
        for name in files:
            if fnmatch.fnmatch(name, pattern):
                result.append(os.path.join(root, name))
    return result


# get neighbors for classical models (ELR, RF)
def load_gene_graphs(gene):

    # graphs dictionary
    graph_dict = {"regnet": RegNetGraph, "genemania": GeneManiaGraph,
                  "humannetv2": HumanNetV2Graph, "funcoup": FunCoupGraph}
    # load graph once for funcoup
    gene_graph_funcoup = graph_dict["funcoup"]()
    # humannetv2
    gene_graph_humannetv2 = graph_dict["humannetv2"]()

    # Read in data: TCGA
    dataset = TCGADataset()
    # Remove duplicate genes!
    dataset.df = dataset.df.loc[:, ~dataset.df.columns.duplicated()]
    # save a copy of dataset, since it will be modified for cancer_type specific samples
    dataset_df_copy = dataset.df

    gene_for_graph = gene
    if gene == "RTK RAS":
        gene_for_graph = "KRAS"
    neighbors_funcoup = list(gene_graph_funcoup.first_degree(gene_for_graph)[0])
    neighbors_funcoup = [n for n in neighbors_funcoup if n in dataset_df_copy.columns.values]

    # modify adj for neighbors- funcoup
    # get subgraph for distinct genes
    neighborhood_funcoup = gene_graph_funcoup.nx_graph.subgraph(neighbors_funcoup).copy()
    # get adj for distinct nodes
    # adj_funcoup = np.asarray(nx.to_numpy_matrix(neighborhood_funcoup))
    # SUBGRAPH NODES ARE NOT ORDERED-ORDER THEM using this line of code.
    neighbors_funcoup = list(neighborhood_funcoup.nodes)

    # adj_humannetv2 = gene_graph_humannetv2.adj()
    neighbors_humannetv2 = list(gene_graph_humannetv2.first_degree(gene_for_graph)[0])
    neighbors_humannetv2 = [n for n in neighbors_humannetv2 if n in dataset_df_copy.columns.values]

    # modify adj for neighbors- humannet
    # get subgraph for distinct genes
    neighborhood_humannetv2 = gene_graph_humannetv2.nx_graph.subgraph(neighbors_humannetv2).copy()
    # get adj for distinct nodes
    # adj_humannetv2 = np.asarray(nx.to_numpy_matrix(neighborhood_humannetv2))
    # SUBGRAPH NODES ARE NOT ORDERED-ORDER THEM using this line of code.
    neighbors_humannetv2 = list(neighborhood_humannetv2.nodes)
    return [neighbors_funcoup, neighbors_humannetv2]

def get_neighbors_for_classical_model(gene_graphs, gene_model, model_type, gene, cancer_type, save_feature_importance=False):
    neighbors_funcoup, neighbors_humannetv2 = gene_graphs
    if model_type == "ELR": feature_importance = gene_model.coef_
    if model_type == "RF": feature_importance = gene_model.feature_importances_

    # Check which neighbor set is closer in length to feature_importance
    funcoup_diff = abs(len(feature_importance) - len(neighbors_funcoup))
    humannetv2_diff = abs(len(feature_importance) - len(neighbors_humannetv2))
    
    if funcoup_diff <= humannetv2_diff:
        # Save feature importance?
        if save_feature_importance:
            pd.DataFrame(
                {"first degree neighbors": neighbors_funcoup, "feature_importance": feature_importance}
            ).to_csv(OUTPUT_DIR + "/Classical_models_feature_importance/" + model_type + "_" + gene + "_" + cancer_type + "_funcoup_feature_importance.csv")

        return pd.Index(neighbors_funcoup).drop_duplicates()
    else:
        # Save feature importance?
        if save_feature_importance:
            pd.DataFrame(
                {"first degree neighbors": neighbors_humannetv2, "feature_importance": feature_importance}
            ).to_csv(OUTPUT_DIR + "/Classical_models_feature_importance/" + model_type + "_" + gene + "_" + cancer_type + "_humannetv2_feature_importance.csv")
        return pd.Index(neighbors_humannetv2).drop_duplicates()
    return 0

def align_data_with_neighbors(data, first_degree_neighbors):
        """
        Align data columns with first degree neighbors used by the model
        
        Parameters:
        -----------
        data : pandas.DataFrame
            Input data with samples as rows and genes as columns
            
        Returns:
        --------
        pandas.DataFrame
            Data aligned with model's first degree neighbors
        """
        if first_degree_neighbors is None:
            print("Warning: No first degree neighbors available, using data as is")
            return data
            
        # Create a new DataFrame with the same index
        aligned_data = pd.DataFrame(index=data.index)
        
        # Find common genes
        common_genes = [x for x in first_degree_neighbors if x in data.columns]
        print(f"Found {len(common_genes)} common genes between model and input data")
        
        # Copy existing columns
        for col in common_genes:
            aligned_data[col] = data[col]
        
        # Add missing columns as zeros
        add_columns = [col for col in first_degree_neighbors if col not in data.columns]
        if add_columns:
            print(f"Adding {len(add_columns)} missing genes as zeros")
            for col in add_columns:
                aligned_data[col] = 0
        
        # Reorder columns to match the model's expected order
        aligned_data = aligned_data.reindex(columns=first_degree_neighbors)
        
        return aligned_data


def generate_STAMP_predictions_for_setup(setup_key, setup_dict, save_to_csv=False):


    #### Run over STAMP models ####
    STAMP_MODELS = []
    if setup_key.split('_')[0] == "setup1":
        STAMP_MODELS = STAMP_MODELS_setup_1
    if setup_key.split('_')[0] == "setup2":
        STAMP_MODELS = STAMP_MODELS_setup_2
    if setup_key.split('_')[0] == "setup3":
        STAMP_MODELS = STAMP_MODELS_setup_3
        

    # Print relevant STAMP_MODELS for the setup
    print("Relevant STAMP_MODELS for", setup_key)
    for model in STAMP_MODELS:
        print(" -", model["name"])

    preds_per_model_list = []
    for model_config in STAMP_MODELS:
        model_name = model_config["name"]
        model_path = model_config["path"]
        model_type = model_config["type"]
        gene = model_config["gene"]
        cancer_type = model_config["cancer_type"]   
    


        # evaluator = ModelEvaluator(model_path, model_type, gene)
        """Load model from file"""
        if model_type == "GCN":
            # Clear any existing pickle state to avoid memory issues
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            # Clear any existing pickle state to avoid memory issues
            if hasattr(pickle, '_Pickler'):
                pickle._Pickler.memo.clear() if hasattr(pickle._Pickler, 'memo') else None
            gene_model = torch.load(model_path)
            # Get the model's first degree neighbors
            neighbors = gene_model.X.columns
                        
        else:
            with open(model_path, 'rb') as file:
                gene_model = pickle.load(file)
            gene_graphs = load_gene_graphs(gene)
            neighbors = get_neighbors_for_classical_model(gene_graphs, gene_model, model_type, gene, cancer_type, save_feature_importance=False)

        # Initialize df list
        preds_per_df_list = []

        for dataset_name, df in setup_dict.items():
            
            print(f"Predicting using " + str(model_name) + " Model, for " + str(dataset_name) + " Data")

            if "SAMPLE_ID" in df.columns:
                SAMPLE_IDs = df["SAMPLE_ID"]
                df = df.drop("SAMPLE_ID", axis=1)
            elif df.index.name == "SAMPLE_ID":
                SAMPLE_IDs = df.index
            else:
                SAMPLE_IDs = df.index  # fallback to index if no SAMPLE_ID found
            

            df = align_data_with_neighbors(df, neighbors)

            # Get predictions
            if model_type == "GCN":
                predictions = gene_model.predict(df)

                bool_predictions = np.argmax(predictions, axis=1)
                linear_predictions = special.logit(predictions[:, 1])
                
                # Handle inf values
                max_value = max(linear_predictions[linear_predictions != math.inf])
                min_value = min(linear_predictions[linear_predictions != -math.inf])
                linear_predictions[linear_predictions == math.inf] = max_value + 1
                linear_predictions[linear_predictions == -math.inf] = min_value - 1
                
                # Convert tensor to numpy array if needed
                if isinstance(bool_predictions, torch.Tensor):
                    bool_predictions = bool_predictions.cpu().numpy()
                if isinstance(linear_predictions, torch.Tensor):
                    linear_predictions = linear_predictions.cpu().numpy()
            
            # if model_type == "ELR":
            #     sigmoid = lambda z: 1 / (1 + np.exp(-z))
            #     probabilities = sigmoid(gene_model.predict(df))
            #     bool_predictions = (probabilities > 0.5).astype(int)
            #     linear_predictions = probabilities

            # if model_type == "RF":
            #     bool_predictions = gene_model.predict(df)
            #     linear_predictions = special.logit(gene_model.predict_proba(df)[:,1])

            # Get the model predictions, passing the dataset to filter neighbors properly
            # bool_predictions, linear_predictions = evaluator.get_predictions(df, calibrate=True)
            

            # Create predictions dataframe
            predictions_df = pd.DataFrame({
                "Sample_ID": SAMPLE_IDs,
                "bool_prediction": bool_predictions,
                "linear_prediction": linear_predictions,
                "gene": gene,
                "cancer_type": cancer_type,
                "model_type": model_type,
                "model_name": model_config["name"],
                "df_name": dataset_name,
                "setup_key": setup_key
            })
            preds_per_df_list.append(predictions_df)

            print(f"Generated predictions for: " + str(dataset_name))
        # For every run over dataframes in setup dict- concat their predictions.
        preds_per_model = None
        if preds_per_df_list:
            preds_per_model = pd.concat(preds_per_df_list, ignore_index=True)
        
        # Save individual model predictions if requested
        if save_to_csv and preds_per_model is not None:
            model_name = model_config["name"]
            filename_model = f"STAMP_predictions_for_{model_name}_{setup_key}.csv"
            preds_per_model.to_csv(os.path.join(PREDICTIONS_OUTPUT_DIR, filename_model), index=False)
        # For Each MODEL, then append this concatenated df as all predictions for that model.

        preds_per_model_list.append(preds_per_model)
        # Clear cache
        # gc.collect()
        if model_type == "GCN":
            torch.cuda.empty_cache()
        del gene_model, neighbors
    # Finally, concatenate all models' predictions into one big df and return it.
    final_preds_df = None
    if preds_per_model_list:
        final_preds_df=pd.concat(preds_per_model_list, ignore_index=True)
    
    if save_to_csv and final_preds_df is not None:
        filename_final = f"STAMP_predictions_for_{setup_key}.csv"
        final_preds_df.to_csv(os.path.join(PREDICTIONS_OUTPUT_DIR, filename_final), index=False)
    return final_preds_df
    