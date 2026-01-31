"""
Tool definitions that wrap existing March Madness functions.

This module converts the existing functionality from march_madness_2025.py
into tools that agents can use.
"""

import os
import sys
import numpy as np
import pandas as pd
import pickle
import logging
from typing import Any, Dict, List, Optional
from pathlib import Path

# Add parent directory to path to import march_madness modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from .base import Tool, ToolRegistry

logger = logging.getLogger(__name__)

# Global reference to the Data object (initialized lazily)
_data_instance = None


def get_data_instance(gender: str = "men"):
    """Get or create the Data instance."""
    global _data_instance
    if _data_instance is None:
        from march_madness_2025 import Data
        _data_instance = Data()
        _data_instance.read_data(gender)
    return _data_instance


def reset_data_instance():
    """Reset the data instance (useful for switching genders)."""
    global _data_instance
    _data_instance = None


# ============================================================================
# DATA LOADING TOOLS
# ============================================================================

def load_data(gender: str = "men") -> Dict[str, Any]:
    """
    Load all NCAA basketball data for the specified gender.

    Args:
        gender: Either 'men' or 'women'

    Returns:
        Dictionary with data loading status and summary
    """
    reset_data_instance()
    data = get_data_instance(gender)

    return {
        "status": "success",
        "gender": gender,
        "teams_count": len(data.teams_pd),
        "regular_season_games": len(data.reg_season_compact_pd),
        "tournament_games": len(data.tourney_compact_pd),
        "seasons_available": sorted(data.reg_season_compact_pd['Season'].unique().tolist()),
        "data_loaded": True
    }


def get_csv_files_list() -> Dict[str, Any]:
    """
    List all available CSV data files.

    Returns:
        Dictionary with categorized file lists
    """
    files_dir = Path(__file__).parent.parent / "files"

    men_files = list(files_dir.glob("M*.csv"))
    women_files = list(files_dir.glob("W*.csv"))
    other_files = [f for f in files_dir.glob("*.csv")
                   if not f.name.startswith(('M', 'W'))]

    return {
        "men_data_files": [f.name for f in men_files],
        "women_data_files": [f.name for f in women_files],
        "shared_files": [f.name for f in other_files],
        "total_files": len(men_files) + len(women_files) + len(other_files)
    }


def read_csv_file(filename: str, nrows: Optional[int] = None) -> Dict[str, Any]:
    """
    Read a specific CSV file and return its contents.

    Args:
        filename: Name of the CSV file
        nrows: Optional limit on rows to read

    Returns:
        Dictionary with file contents and schema
    """
    files_dir = Path(__file__).parent.parent / "files"
    file_path = files_dir / filename

    if not file_path.exists():
        return {"error": f"File not found: {filename}"}

    df = pd.read_csv(file_path, nrows=nrows)

    return {
        "filename": filename,
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "sample_data": df.head(5).to_dict(orient='records'),
        "null_counts": df.isnull().sum().to_dict()
    }


def get_data_summary() -> Dict[str, Any]:
    """
    Get a comprehensive summary of all loaded data.

    Returns:
        Dictionary with data statistics and availability
    """
    data = get_data_instance()

    summary = {
        "regular_season": {
            "compact_games": len(data.reg_season_compact_pd),
            "detailed_games": len(data.reg_season_detailed_pd),
            "season_range": [
                int(data.reg_season_compact_pd['Season'].min()),
                int(data.reg_season_compact_pd['Season'].max())
            ]
        },
        "tournament": {
            "compact_games": len(data.tourney_compact_pd),
            "detailed_games": len(data.tourney_detailed_pd),
            "seeds_entries": len(data.tourney_seeds_pd)
        },
        "teams": {
            "total_teams": len(data.teams_pd),
            "sample_teams": data.teams_pd['TeamName'].head(10).tolist()
        },
        "features": {
            "possession_stats_added": 'Wposs' in data.filtered_regular.columns
        }
    }

    return summary


# ============================================================================
# DATA CLEANING TOOLS
# ============================================================================

def check_data_quality(dataframe_name: str) -> Dict[str, Any]:
    """
    Check data quality for a specific dataframe.

    Args:
        dataframe_name: Name of the dataframe to check
            Options: 'regular_season', 'tournament', 'teams', 'seeds'

    Returns:
        Dictionary with quality metrics
    """
    data = get_data_instance()

    df_map = {
        'regular_season': data.filtered_regular,
        'tournament': data.tourney_detailed_pd,
        'teams': data.teams_pd,
        'seeds': data.tourney_seeds_pd
    }

    if dataframe_name not in df_map:
        return {"error": f"Unknown dataframe: {dataframe_name}. Options: {list(df_map.keys())}"}

    df = df_map[dataframe_name]

    quality = {
        "dataframe": dataframe_name,
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "missing_percentage": (df.isnull().sum() / len(df) * 100).to_dict(),
        "duplicate_rows": df.duplicated().sum(),
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "categorical_columns": df.select_dtypes(include=['object']).columns.tolist()
    }

    # Check for outliers in numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    if len(numeric_df.columns) > 0:
        q1 = numeric_df.quantile(0.25)
        q3 = numeric_df.quantile(0.75)
        iqr = q3 - q1
        outliers = ((numeric_df < (q1 - 1.5 * iqr)) | (numeric_df > (q3 + 1.5 * iqr))).sum()
        quality["outliers_per_column"] = outliers.to_dict()

    return quality


def get_team_info(team_name: Optional[str] = None, team_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Get information about a specific team.

    Args:
        team_name: Team name to look up
        team_id: Team ID to look up

    Returns:
        Dictionary with team information
    """
    data = get_data_instance()

    if team_name:
        team_row = data.teams_pd[data.teams_pd['TeamName'] == team_name]
    elif team_id:
        team_row = data.teams_pd[data.teams_pd['TeamID'] == team_id]
    else:
        return {"error": "Must provide either team_name or team_id"}

    if len(team_row) == 0:
        return {"error": f"Team not found: {team_name or team_id}"}

    team_id = int(team_row['TeamID'].iloc[0])
    team_name = team_row['TeamName'].iloc[0]

    tourney_appearances = data.getTourneyAppearances(team_id)

    return {
        "team_id": team_id,
        "team_name": team_name,
        "first_d1_season": int(team_row['FirstD1Season'].iloc[0]),
        "last_d1_season": int(team_row['LastD1Season'].iloc[0]),
        "tournament_appearances": tourney_appearances,
        "is_power_6": bool(data.checkPower6Conference(team_id, 2024))
    }


def clean_data_for_training(start_year: int = 2003, end_year: int = 2024) -> Dict[str, Any]:
    """
    Prepare and clean data for model training.

    Args:
        start_year: First year to include
        end_year: Last year to include

    Returns:
        Dictionary with cleaning summary
    """
    data = get_data_instance()

    # Filter by years
    reg_filtered = data.filtered_regular[
        (data.filtered_regular['Season'] >= start_year) &
        (data.filtered_regular['Season'] <= end_year)
    ]

    tourney_filtered = data.tourney_detailed_pd[
        (data.tourney_detailed_pd['Season'] >= start_year) &
        (data.tourney_detailed_pd['Season'] <= end_year)
    ]

    # Check for any remaining issues
    reg_nulls = reg_filtered.isnull().sum().sum()
    tourney_nulls = tourney_filtered.isnull().sum().sum()

    return {
        "status": "success",
        "year_range": [start_year, end_year],
        "regular_season_games": len(reg_filtered),
        "tournament_games": len(tourney_filtered),
        "remaining_null_values": {
            "regular_season": int(reg_nulls),
            "tournament": int(tourney_nulls)
        },
        "ready_for_training": reg_nulls == 0 and tourney_nulls == 0
    }


# ============================================================================
# FEATURE ENGINEERING TOOLS
# ============================================================================

def get_season_features(team_id: int, year: int) -> Dict[str, Any]:
    """
    Get the feature vector for a team in a specific season.

    Args:
        team_id: Team ID
        year: Season year

    Returns:
        Dictionary with feature values
    """
    data = get_data_instance()

    try:
        features = data.getSeasonData(team_id, year)
        feature_names = [
            'numWins', 'avgPoss', 'totalPointsPerPoss', 'totalOppPointsPerPoss',
            'totalfgmPerPoss', 'totalOppFgmPerPoss', 'totalfgaPerPoss', 'totalOppFgaPerPoss',
            'totalfgm3PerPoss', 'totalOppFgm3PerPoss', 'totalfga3PerPoss', 'totalOppFga3PerPoss',
            'totalftmPerPoss', 'totalOppFtmPerPoss', 'totalftaPerPoss', 'totalOppFtaPerPoss',
            'totalorPerPoss', 'totalOppOrPerPoss', 'totaldrPerPoss', 'totalOppDrPerPoss',
            'totalastPerPoss', 'totalOppAstPerPoss', 'totaltoPerPoss', 'totalOppToPerPoss',
            'totalstlPerPoss', 'totalOppStlPerPoss', 'totalblkPerPoss', 'totalOppBlkPerPoss',
            'totalpfPerPoss', 'totalOppPfPerPoss', 'totalDrEff', 'totalOrEff',
            'totalBlkEff', 'totalOppBlkEff', 'stlPerDr', 'oppStlPerDr',
            'Power6Conference', 'tournamentSeed', 'ord_rank', 'TourneyAppearances',
            'sos', 'srs', 'Quality_G_Count', 'Quality_F_Count'
        ]

        return {
            "team_id": team_id,
            "year": year,
            "features": dict(zip(feature_names, features)),
            "feature_count": len(features)
        }
    except Exception as e:
        return {"error": str(e), "team_id": team_id, "year": year}


def compare_teams(team1_id: int, team2_id: int, year: int) -> Dict[str, Any]:
    """
    Compare two teams and get their matchup difference vector.

    Args:
        team1_id: First team ID
        team2_id: Second team ID
        year: Season year

    Returns:
        Dictionary with comparison data
    """
    data = get_data_instance()

    try:
        diff = data.compareTwoTeams(team1_id, team2_id, year)
        team1_name = data.getTeamName(team1_id)
        team2_name = data.getTeamName(team2_id)

        return {
            "team1": {"id": team1_id, "name": team1_name},
            "team2": {"id": team2_id, "name": team2_name},
            "year": year,
            "difference_vector": diff,
            "feature_count": len(diff)
        }
    except Exception as e:
        return {"error": str(e)}


def create_training_data(start_year: int = 2003, end_year: int = 2024) -> Dict[str, Any]:
    """
    Create training data matrices X and y.

    Args:
        start_year: First year to include
        end_year: Last year to include

    Returns:
        Dictionary with training data summary
    """
    data = get_data_instance()

    try:
        X, y = data.createTrainingSet(range(start_year, end_year + 1))

        # Save to files
        save_dir = Path(__file__).parent.parent / "2025_saved_data"
        save_dir.mkdir(exist_ok=True)

        np.save(save_dir / f"{data.gender}_xTrain.npy", X)
        np.save(save_dir / f"{data.gender}_yTrain.npy", y)

        data.xTrain = X
        data.yTrain = y

        return {
            "status": "success",
            "X_shape": X.shape,
            "y_shape": y.shape,
            "positive_samples": int(np.sum(y)),
            "negative_samples": int(len(y) - np.sum(y)),
            "class_balance": float(np.mean(y)),
            "saved_to": str(save_dir)
        }
    except Exception as e:
        return {"error": str(e)}


def load_training_data() -> Dict[str, Any]:
    """
    Load previously saved training data.

    Returns:
        Dictionary with loaded data summary
    """
    data = get_data_instance()
    save_dir = Path(__file__).parent.parent / "2025_saved_data"

    X_path = save_dir / f"{data.gender}_xTrain.npy"
    y_path = save_dir / f"{data.gender}_yTrain.npy"

    if not X_path.exists() or not y_path.exists():
        return {"error": "Training data not found. Run create_training_data first."}

    X = np.load(X_path)
    y = np.load(y_path)

    data.xTrain = X
    data.yTrain = y

    return {
        "status": "success",
        "X_shape": X.shape,
        "y_shape": y.shape,
        "loaded_from": str(save_dir)
    }


# ============================================================================
# MODEL TRAINING TOOLS
# ============================================================================

def train_model(
    model_type: str = "xgboost",
    metric: str = "accuracy"
) -> Dict[str, Any]:
    """
    Train a classification model.

    Args:
        model_type: Type of model ('xgboost', 'logistic', 'ensemble')
        metric: Metric to optimize ('accuracy', 'precision', 'recall', 'f1')

    Returns:
        Dictionary with training results
    """
    data = get_data_instance()

    if not hasattr(data, 'xTrain') or data.xTrain is None:
        return {"error": "Training data not loaded. Run load_training_data first."}

    try:
        if model_type == "xgboost":
            data.train_full_model()
            return {
                "status": "success",
                "model_type": model_type,
                "model_saved": True,
                "message": "XGBoost model trained and saved"
            }
        else:
            results = data.train_classifiers(data.xTrain, data.yTrain, metric=metric)
            return {
                "status": "success",
                "model_type": model_type,
                "results": {
                    name: {
                        "avg_train_accuracy": r.get("avg_train_accuracy"),
                        "avg_val_accuracy": r.get("avg_val_accuracy"),
                        "avg_train_f1": r.get("avg_train_f1"),
                        "avg_val_f1": r.get("avg_val_f1"),
                        "avg_train_brier": r.get("avg_train_brier"),
                        "avg_val_brier": r.get("avg_val_brier")
                    }
                    for name, r in results.items()
                }
            }
    except Exception as e:
        return {"error": str(e)}


def load_trained_model() -> Dict[str, Any]:
    """
    Load a previously trained model.

    Returns:
        Dictionary with model loading status
    """
    data = get_data_instance()
    save_dir = Path(__file__).parent.parent / "2025_saved_data"

    model_path = save_dir / f"{data.gender}_main_classifier.mdl"
    scaler_path = save_dir / f"{data.gender}_main_scaler.pkl"

    if not model_path.exists():
        return {"error": "Model not found. Train a model first."}

    with open(model_path, 'rb') as f:
        data.calibrated_model = pickle.load(f)

    if scaler_path.exists():
        with open(scaler_path, 'rb') as f:
            data.scaler = pickle.load(f)

    return {
        "status": "success",
        "model_loaded": True,
        "scaler_loaded": scaler_path.exists()
    }


def perform_feature_selection(n_features: int = 15) -> Dict[str, Any]:
    """
    Perform recursive feature elimination to select important features.

    Args:
        n_features: Minimum number of features to select

    Returns:
        Dictionary with feature selection results
    """
    data = get_data_instance()

    if not hasattr(data, 'xTrain') or data.xTrain is None:
        return {"error": "Training data not loaded."}

    from sklearn.linear_model import LogisticRegression
    from xgboost import XGBClassifier

    feature_names = [
        'numWins', 'avgPoss', 'totalPointsPerPoss', 'totalOppPointsPerPoss',
        'totalfgmPerPoss', 'totalOppFgmPerPoss', 'totalfgaPerPoss', 'totalOppFgaPerPoss',
        'totalfgm3PerPoss', 'totalOppFgm3PerPoss', 'totalfga3PerPoss', 'totalOppFga3PerPoss',
        'totalftmPerPoss', 'totalOppFtmPerPoss', 'totalftaPerPoss', 'totalOppFtaPerPoss',
        'totalorPerPoss', 'totalOppOrPerPoss', 'totaldrPerPoss', 'totalOppDrPerPoss',
        'totalastPerPoss', 'totalOppAstPerPoss', 'totaltoPerPoss', 'totalOppToPerPoss',
        'totalstlPerPoss', 'totalOppStlPerPoss', 'totalblkPerPoss', 'totalOppBlkPerPoss',
        'totalpfPerPoss', 'totalOppPfPerPoss', 'totalDrEff', 'totalOrEff',
        'totalBlkEff', 'totalOppBlkEff', 'stlPerDr', 'oppStlPerDr',
        'Power6Conference', 'tournamentSeed', 'ord_rank', 'TourneyAppearances',
        'sos', 'srs', 'Quality_G_Count', 'Quality_F_Count', 'home'
    ]

    try:
        X_new, dropped, importance_df, mask = data.recursive_feature_elimination(
            data.xTrain, data.yTrain, feature_names, XGBClassifier()
        )

        selected = [f for f, m in zip(feature_names, mask) if m]

        return {
            "status": "success",
            "original_features": len(feature_names),
            "selected_features": len(selected),
            "selected": selected,
            "dropped": dropped,
            "importance": importance_df.to_dict('records') if importance_df is not None else None
        }
    except Exception as e:
        return {"error": str(e)}


# ============================================================================
# PREDICTION TOOLS
# ============================================================================

def predict_game(team1_id: int, team2_id: int, year: int, home: int = 0) -> Dict[str, Any]:
    """
    Predict the outcome of a game between two teams.

    Args:
        team1_id: First team ID
        team2_id: Second team ID
        year: Season year
        home: Home court advantage (-1=away, 0=neutral, 1=home for team1)

    Returns:
        Dictionary with prediction results
    """
    data = get_data_instance()

    if not hasattr(data, 'calibrated_model') or data.calibrated_model is None:
        return {"error": "Model not loaded. Run load_trained_model first."}

    try:
        team1_vector = np.array(data.getSeasonData(team1_id, year))
        team2_vector = np.array(data.getSeasonData(team2_id, year))

        diff = team1_vector - team2_vector
        diff = np.append(diff, home)

        # Apply feature selection mask if available
        if hasattr(data, 'main_mask') and data.main_mask is not None:
            diff = diff[data.main_mask]

        diff_scaled = data.scaler.transform(diff.reshape(1, -1))
        prob = data.calibrated_model.predict_proba(diff_scaled)[0][1]

        team1_name = data.getTeamName(team1_id)
        team2_name = data.getTeamName(team2_id)

        return {
            "team1": {"id": team1_id, "name": team1_name, "win_probability": float(prob)},
            "team2": {"id": team2_id, "name": team2_name, "win_probability": float(1 - prob)},
            "predicted_winner": team1_name if prob > 0.5 else team2_name,
            "confidence": float(max(prob, 1 - prob)),
            "home_advantage": home
        }
    except Exception as e:
        return {"error": str(e)}


# ============================================================================
# EVALUATION TOOLS
# ============================================================================

def evaluate_model_performance() -> Dict[str, Any]:
    """
    Evaluate the current model's performance on held-out data.

    Returns:
        Dictionary with evaluation metrics
    """
    data = get_data_instance()

    if not hasattr(data, 'calibrated_model') or data.calibrated_model is None:
        return {"error": "Model not loaded."}

    if not hasattr(data, 'xTrain') or data.xTrain is None:
        return {"error": "Training data not loaded."}

    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import brier_score_loss

    try:
        # Get cross-validation scores
        cv_accuracy = cross_val_score(
            data.calibrated_model, data.xTrain, data.yTrain, cv=5, scoring='accuracy'
        )
        cv_precision = cross_val_score(
            data.calibrated_model, data.xTrain, data.yTrain, cv=5, scoring='precision'
        )
        cv_recall = cross_val_score(
            data.calibrated_model, data.xTrain, data.yTrain, cv=5, scoring='recall'
        )
        cv_f1 = cross_val_score(
            data.calibrated_model, data.xTrain, data.yTrain, cv=5, scoring='f1'
        )

        return {
            "status": "success",
            "accuracy": {
                "mean": float(cv_accuracy.mean()),
                "std": float(cv_accuracy.std()),
                "scores": cv_accuracy.tolist()
            },
            "precision": {
                "mean": float(cv_precision.mean()),
                "std": float(cv_precision.std())
            },
            "recall": {
                "mean": float(cv_recall.mean()),
                "std": float(cv_recall.std())
            },
            "f1": {
                "mean": float(cv_f1.mean()),
                "std": float(cv_f1.std())
            }
        }
    except Exception as e:
        return {"error": str(e)}


def backtest_tournament(year: int) -> Dict[str, Any]:
    """
    Backtest the model on a specific tournament year.

    Args:
        year: Tournament year to backtest

    Returns:
        Dictionary with backtest results
    """
    data = get_data_instance()

    if not hasattr(data, 'calibrated_model') or data.calibrated_model is None:
        return {"error": "Model not loaded."}

    try:
        tourney_games = data.tourney_compact_pd[data.tourney_compact_pd['Season'] == year]

        correct = 0
        total = 0
        predictions = []

        for _, game in tourney_games.iterrows():
            winner_id = game['WTeamID']
            loser_id = game['LTeamID']

            result = predict_game(winner_id, loser_id, year, 0)
            if 'error' in result:
                continue

            pred_winner_id = winner_id if result['team1']['win_probability'] > 0.5 else loser_id
            is_correct = pred_winner_id == winner_id

            if is_correct:
                correct += 1
            total += 1

            predictions.append({
                "actual_winner": data.getTeamName(winner_id),
                "actual_loser": data.getTeamName(loser_id),
                "predicted_correctly": is_correct,
                "confidence": result['confidence']
            })

        return {
            "year": year,
            "total_games": total,
            "correct_predictions": correct,
            "accuracy": float(correct / total) if total > 0 else 0,
            "sample_predictions": predictions[:10]
        }
    except Exception as e:
        return {"error": str(e)}


# ============================================================================
# TOOL REGISTRATION
# ============================================================================

def create_tool_registry() -> ToolRegistry:
    """Create and populate the tool registry with all available tools."""
    registry = ToolRegistry()

    # Data Loading Tools
    registry.register(Tool(
        name="load_data",
        description="Load all NCAA basketball data for men's or women's tournaments",
        function=load_data,
        parameters={
            "gender": {"type": "string", "description": "Either 'men' or 'women'", "enum": ["men", "women"]}
        },
        required_params=[]
    ), category="data_loading")

    registry.register(Tool(
        name="get_csv_files_list",
        description="List all available CSV data files in the project",
        function=get_csv_files_list,
        parameters={},
        required_params=[]
    ), category="data_loading")

    registry.register(Tool(
        name="read_csv_file",
        description="Read a specific CSV file and get its schema and sample data",
        function=read_csv_file,
        parameters={
            "filename": {"type": "string", "description": "Name of the CSV file to read"},
            "nrows": {"type": "integer", "description": "Optional limit on rows to read"}
        },
        required_params=["filename"]
    ), category="data_loading")

    registry.register(Tool(
        name="get_data_summary",
        description="Get a comprehensive summary of all loaded data",
        function=get_data_summary,
        parameters={},
        required_params=[]
    ), category="data_loading")

    # Data Cleaning Tools
    registry.register(Tool(
        name="check_data_quality",
        description="Check data quality metrics for a specific dataframe",
        function=check_data_quality,
        parameters={
            "dataframe_name": {
                "type": "string",
                "description": "Name of dataframe to check",
                "enum": ["regular_season", "tournament", "teams", "seeds"]
            }
        },
        required_params=["dataframe_name"]
    ), category="data_cleaning")

    registry.register(Tool(
        name="get_team_info",
        description="Get detailed information about a specific team",
        function=get_team_info,
        parameters={
            "team_name": {"type": "string", "description": "Team name to look up"},
            "team_id": {"type": "integer", "description": "Team ID to look up"}
        },
        required_params=[]
    ), category="data_cleaning")

    registry.register(Tool(
        name="clean_data_for_training",
        description="Prepare and clean data for model training",
        function=clean_data_for_training,
        parameters={
            "start_year": {"type": "integer", "description": "First year to include"},
            "end_year": {"type": "integer", "description": "Last year to include"}
        },
        required_params=[]
    ), category="data_cleaning")

    # Feature Engineering Tools
    registry.register(Tool(
        name="get_season_features",
        description="Get the feature vector for a team in a specific season",
        function=get_season_features,
        parameters={
            "team_id": {"type": "integer", "description": "Team ID"},
            "year": {"type": "integer", "description": "Season year"}
        },
        required_params=["team_id", "year"]
    ), category="feature_engineering")

    registry.register(Tool(
        name="compare_teams",
        description="Compare two teams and get their matchup difference vector",
        function=compare_teams,
        parameters={
            "team1_id": {"type": "integer", "description": "First team ID"},
            "team2_id": {"type": "integer", "description": "Second team ID"},
            "year": {"type": "integer", "description": "Season year"}
        },
        required_params=["team1_id", "team2_id", "year"]
    ), category="feature_engineering")

    registry.register(Tool(
        name="create_training_data",
        description="Create training data matrices X and y from historical data",
        function=create_training_data,
        parameters={
            "start_year": {"type": "integer", "description": "First year to include"},
            "end_year": {"type": "integer", "description": "Last year to include"}
        },
        required_params=[]
    ), category="feature_engineering")

    registry.register(Tool(
        name="load_training_data",
        description="Load previously saved training data",
        function=load_training_data,
        parameters={},
        required_params=[]
    ), category="feature_engineering")

    # Model Training Tools
    registry.register(Tool(
        name="train_model",
        description="Train a classification model on the loaded data",
        function=train_model,
        parameters={
            "model_type": {
                "type": "string",
                "description": "Type of model to train",
                "enum": ["xgboost", "logistic", "ensemble"]
            },
            "metric": {
                "type": "string",
                "description": "Metric to optimize",
                "enum": ["accuracy", "precision", "recall", "f1"]
            }
        },
        required_params=[]
    ), category="model_training")

    registry.register(Tool(
        name="load_trained_model",
        description="Load a previously trained model from disk",
        function=load_trained_model,
        parameters={},
        required_params=[]
    ), category="model_training")

    registry.register(Tool(
        name="perform_feature_selection",
        description="Perform recursive feature elimination to find important features",
        function=perform_feature_selection,
        parameters={
            "n_features": {"type": "integer", "description": "Minimum number of features to select"}
        },
        required_params=[]
    ), category="model_training")

    # Prediction Tools
    registry.register(Tool(
        name="predict_game",
        description="Predict the outcome of a game between two teams",
        function=predict_game,
        parameters={
            "team1_id": {"type": "integer", "description": "First team ID"},
            "team2_id": {"type": "integer", "description": "Second team ID"},
            "year": {"type": "integer", "description": "Season year"},
            "home": {"type": "integer", "description": "Home court (-1=away, 0=neutral, 1=home for team1)"}
        },
        required_params=["team1_id", "team2_id", "year"]
    ), category="prediction")

    # Evaluation Tools
    registry.register(Tool(
        name="evaluate_model_performance",
        description="Evaluate the model's performance using cross-validation",
        function=evaluate_model_performance,
        parameters={},
        required_params=[]
    ), category="evaluation")

    registry.register(Tool(
        name="backtest_tournament",
        description="Backtest the model on a historical tournament",
        function=backtest_tournament,
        parameters={
            "year": {"type": "integer", "description": "Tournament year to backtest"}
        },
        required_params=["year"]
    ), category="evaluation")

    # =========================================================================
    # CODE INSPECTION & RESEARCH TOOLS
    # =========================================================================

    registry.register(Tool(
        name="read_source_file",
        description="Read a Python source file to understand existing code patterns",
        function=read_source_file,
        parameters={
            "filename": {"type": "string", "description": "Filename to read (e.g., 'march_madness_2025.py')"}
        },
        required_params=["filename"]
    ), category="research")

    registry.register(Tool(
        name="list_functions_in_file",
        description="List all functions and classes defined in a Python file",
        function=list_functions_in_file,
        parameters={
            "filename": {"type": "string", "description": "Filename to analyze"}
        },
        required_params=["filename"]
    ), category="research")

    registry.register(Tool(
        name="get_function_source",
        description="Get the source code of a specific function",
        function=get_function_source,
        parameters={
            "filename": {"type": "string", "description": "File containing the function"},
            "function_name": {"type": "string", "description": "Name of the function"}
        },
        required_params=["filename", "function_name"]
    ), category="research")

    registry.register(Tool(
        name="analyze_feature_coverage",
        description="Analyze what features are currently used vs potentially available",
        function=analyze_feature_coverage,
        parameters={},
        required_params=[]
    ), category="research")

    registry.register(Tool(
        name="suggest_new_features",
        description="Suggest new features that could be engineered from existing data",
        function=suggest_new_features,
        parameters={},
        required_params=[]
    ), category="research")

    registry.register(Tool(
        name="list_available_models",
        description="List ML models available for experimentation",
        function=list_available_models,
        parameters={},
        required_params=[]
    ), category="research")

    # =========================================================================
    # EXPERIMENTAL MODEL TOOLS
    # =========================================================================

    registry.register(Tool(
        name="train_custom_model",
        description="Train a model with custom configuration",
        function=train_custom_model,
        parameters={
            "model_type": {"type": "string", "description": "Model type: xgboost, random_forest, gradient_boosting, neural_net, svm, knn"},
            "hyperparameters": {"type": "object", "description": "Model hyperparameters as dict"},
            "use_feature_selection": {"type": "boolean", "description": "Whether to use RFECV"}
        },
        required_params=["model_type"]
    ), category="experimental")

    registry.register(Tool(
        name="create_custom_feature",
        description="Create a new feature from existing data columns",
        function=create_custom_feature,
        parameters={
            "feature_name": {"type": "string", "description": "Name for the new feature"},
            "formula": {"type": "string", "description": "Python expression using existing feature names"},
            "description": {"type": "string", "description": "Description of what this feature represents"}
        },
        required_params=["feature_name", "formula"]
    ), category="experimental")

    registry.register(Tool(
        name="test_feature_importance",
        description="Test the importance of a specific feature or set of features",
        function=test_feature_importance,
        parameters={
            "feature_indices": {"type": "array", "description": "List of feature indices to test"}
        },
        required_params=["feature_indices"]
    ), category="experimental")

    registry.register(Tool(
        name="run_experiment",
        description="Run a controlled experiment comparing configurations",
        function=run_experiment,
        parameters={
            "experiment_name": {"type": "string", "description": "Name for this experiment"},
            "configurations": {"type": "array", "description": "List of config dicts to compare"}
        },
        required_params=["experiment_name", "configurations"]
    ), category="experimental")

    registry.register(Tool(
        name="get_experiment_results",
        description="Get results from previous experiments",
        function=get_experiment_results,
        parameters={},
        required_params=[]
    ), category="experimental")

    # =========================================================================
    # METRICS TRACKING & VISUALIZATION TOOLS
    # =========================================================================

    registry.register(Tool(
        name="record_metrics",
        description="Record metrics for the current iteration (accuracy, precision, recall, f1)",
        function=record_metrics,
        parameters={
            "iteration": {"type": "integer", "description": "Iteration number"},
            "accuracy": {"type": "number", "description": "Model accuracy"},
            "precision": {"type": "number", "description": "Optional precision score"},
            "recall": {"type": "number", "description": "Optional recall score"},
            "f1": {"type": "number", "description": "Optional F1 score"},
            "brier_score": {"type": "number", "description": "Optional Brier score"},
            "model_type": {"type": "string", "description": "Type of model used"},
            "features_used": {"type": "integer", "description": "Number of features used"},
            "notes": {"type": "string", "description": "Optional notes about this iteration"}
        },
        required_params=["iteration", "accuracy"]
    ), category="visualization")

    registry.register(Tool(
        name="get_metrics_history",
        description="Get the full history of recorded metrics across all iterations",
        function=get_metrics_history,
        parameters={},
        required_params=[]
    ), category="visualization")

    registry.register(Tool(
        name="check_convergence",
        description="Check if the model has converged and should stop training",
        function=check_convergence,
        parameters={
            "patience": {"type": "integer", "description": "Number of iterations to look back (default: 3)"},
            "min_improvement": {"type": "number", "description": "Minimum improvement threshold (default: 0.005)"},
            "metric": {"type": "string", "description": "Metric to check (default: accuracy)"}
        },
        required_params=[]
    ), category="visualization")

    registry.register(Tool(
        name="plot_metrics_history",
        description="Create a plot of metrics over iterations and save to file",
        function=plot_metrics_history,
        parameters={
            "metrics": {"type": "array", "description": "List of metrics to plot (default: accuracy, f1)"},
            "save_path": {"type": "string", "description": "Optional path to save the plot"},
            "show_annotations": {"type": "boolean", "description": "Whether to annotate best points"}
        },
        required_params=[]
    ), category="visualization")

    registry.register(Tool(
        name="plot_experiment_comparison",
        description="Create a comparison plot of different experiments",
        function=plot_experiment_comparison,
        parameters={
            "experiment_names": {"type": "array", "description": "Names of experiments to compare"},
            "metric": {"type": "string", "description": "Metric to compare (default: accuracy)"},
            "save_path": {"type": "string", "description": "Optional path to save the plot"}
        },
        required_params=[]
    ), category="visualization")

    registry.register(Tool(
        name="generate_progress_report",
        description="Generate a comprehensive progress report with recommendations",
        function=generate_progress_report,
        parameters={},
        required_params=[]
    ), category="visualization")

    registry.register(Tool(
        name="save_metrics_report",
        description="Save a detailed metrics report to a JSON file",
        function=save_metrics_report,
        parameters={
            "filepath": {"type": "string", "description": "Optional path to save the report"}
        },
        required_params=[]
    ), category="visualization")

    return registry


# ============================================================================
# CODE INSPECTION FUNCTIONS
# ============================================================================

def read_source_file(filename: str) -> Dict[str, Any]:
    """
    Read a Python source file to understand existing code patterns.

    Args:
        filename: Name of file to read

    Returns:
        Dictionary with file contents and metadata
    """
    import ast

    project_root = Path(__file__).parent.parent
    file_path = project_root / filename

    if not file_path.exists():
        # Try in agents directory
        file_path = Path(__file__).parent / filename
        if not file_path.exists():
            return {"error": f"File not found: {filename}"}

    try:
        with open(file_path, 'r') as f:
            content = f.read()

        # Parse to get structure
        tree = ast.parse(content)

        imports = []
        functions = []
        classes = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imports.append(f"{node.module}: {[a.name for a in node.names]}")
            elif isinstance(node, ast.FunctionDef):
                functions.append({
                    "name": node.name,
                    "args": [a.arg for a in node.args.args],
                    "lineno": node.lineno,
                    "docstring": ast.get_docstring(node)
                })
            elif isinstance(node, ast.ClassDef):
                methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                classes.append({
                    "name": node.name,
                    "methods": methods,
                    "lineno": node.lineno
                })

        return {
            "filename": filename,
            "line_count": len(content.split('\n')),
            "imports": imports[:20],  # Limit to avoid too much output
            "functions": functions,
            "classes": classes,
            "content_preview": content[:2000] + "..." if len(content) > 2000 else content
        }
    except Exception as e:
        return {"error": str(e)}


def list_functions_in_file(filename: str) -> Dict[str, Any]:
    """
    List all functions and classes in a Python file.

    Args:
        filename: File to analyze

    Returns:
        Dictionary with function and class listings
    """
    result = read_source_file(filename)
    if "error" in result:
        return result

    return {
        "filename": filename,
        "functions": [
            {"name": f["name"], "args": f["args"], "has_docstring": f["docstring"] is not None}
            for f in result["functions"]
        ],
        "classes": result["classes"]
    }


def get_function_source(filename: str, function_name: str) -> Dict[str, Any]:
    """
    Get the source code of a specific function.

    Args:
        filename: File containing the function
        function_name: Name of the function

    Returns:
        Dictionary with function source code
    """
    import ast
    import inspect

    project_root = Path(__file__).parent.parent
    file_path = project_root / filename

    if not file_path.exists():
        file_path = Path(__file__).parent / filename
        if not file_path.exists():
            return {"error": f"File not found: {filename}"}

    try:
        with open(file_path, 'r') as f:
            content = f.read()

        tree = ast.parse(content)
        lines = content.split('\n')

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == function_name:
                # Get the source lines
                start_line = node.lineno - 1
                end_line = node.end_lineno if hasattr(node, 'end_lineno') else start_line + 50

                source_lines = lines[start_line:end_line]
                source = '\n'.join(source_lines)

                return {
                    "function_name": function_name,
                    "filename": filename,
                    "start_line": node.lineno,
                    "args": [a.arg for a in node.args.args],
                    "docstring": ast.get_docstring(node),
                    "source": source
                }

        return {"error": f"Function '{function_name}' not found in {filename}"}
    except Exception as e:
        return {"error": str(e)}


def analyze_feature_coverage() -> Dict[str, Any]:
    """
    Analyze what features are currently used vs potentially available.

    Returns:
        Dictionary with feature analysis
    """
    data = get_data_instance()

    # Current features used in getSeasonData
    current_features = [
        'numWins', 'avgPoss', 'totalPointsPerPoss', 'totalOppPointsPerPoss',
        'totalfgmPerPoss', 'totalOppFgmPerPoss', 'totalfgaPerPoss', 'totalOppFgaPerPoss',
        'totalfgm3PerPoss', 'totalOppFgm3PerPoss', 'totalfga3PerPoss', 'totalOppFga3PerPoss',
        'totalftmPerPoss', 'totalOppFtmPerPoss', 'totalftaPerPoss', 'totalOppFtaPerPoss',
        'totalorPerPoss', 'totalOppOrPerPoss', 'totaldrPerPoss', 'totalOppDrPerPoss',
        'totalastPerPoss', 'totalOppAstPerPoss', 'totaltoPerPoss', 'totalOppToPerPoss',
        'totalstlPerPoss', 'totalOppStlPerPoss', 'totalblkPerPoss', 'totalOppBlkPerPoss',
        'totalpfPerPoss', 'totalOppPfPerPoss', 'totalDrEff', 'totalOrEff',
        'totalBlkEff', 'totalOppBlkEff', 'stlPerDr', 'oppStlPerDr',
        'Power6Conference', 'tournamentSeed', 'ord_rank', 'TourneyAppearances',
        'sos', 'srs', 'Quality_G_Count', 'Quality_F_Count'
    ]

    # Available columns in the data
    reg_columns = list(data.filtered_regular.columns)
    tourney_columns = list(data.tourney_detailed_pd.columns)

    # Potential features not yet used
    potential_features = [
        "Win streak entering tournament",
        "Performance vs ranked opponents",
        "Home/Away win percentage",
        "Scoring variance/consistency",
        "Clutch performance (close games)",
        "Conference tournament performance",
        "Historical tournament seed performance",
        "Momentum (recent games performance)",
        "Opponent-adjusted efficiency",
        "Four factors (eFG%, TOV%, ORB%, FT rate)",
        "Pace-adjusted stats",
        "Pythagorean win expectation",
        "Head-to-head history",
        "Travel distance to game",
        "Days rest before game"
    ]

    return {
        "current_feature_count": len(current_features),
        "current_features": current_features,
        "available_columns": {
            "regular_season": reg_columns,
            "tournament": tourney_columns
        },
        "potential_new_features": potential_features,
        "coverage_assessment": "Current features focus on per-possession efficiency. "
                              "Potential improvements: temporal features (momentum, streaks), "
                              "context features (opponent quality adjustments), "
                              "and advanced metrics (four factors, Pythagorean expectation)."
    }


def suggest_new_features() -> Dict[str, Any]:
    """
    Suggest new features that could be engineered from existing data.

    Returns:
        Dictionary with feature suggestions and implementation hints
    """
    suggestions = [
        {
            "name": "win_streak",
            "description": "Number of consecutive wins entering the tournament",
            "implementation": "Track WTeamID wins in chronological order, count streak at DayNum cutoff",
            "expected_value": "Teams on hot streaks may perform better",
            "difficulty": "medium"
        },
        {
            "name": "close_game_win_pct",
            "description": "Win percentage in games decided by 5 points or less",
            "implementation": "Filter games where abs(WScore - LScore) <= 5, calculate win rate",
            "expected_value": "Clutch teams may handle tournament pressure better",
            "difficulty": "easy"
        },
        {
            "name": "scoring_variance",
            "description": "Standard deviation of points scored",
            "implementation": "Calculate std of WScore where team is winner + LScore where team is loser",
            "expected_value": "Consistent teams may be more predictable",
            "difficulty": "easy"
        },
        {
            "name": "road_warrior_index",
            "description": "Performance differential between home and away games",
            "implementation": "Compare avg point differential in H vs A games",
            "expected_value": "Teams that play well on road handle neutral sites better",
            "difficulty": "easy"
        },
        {
            "name": "quality_wins",
            "description": "Number of wins against top-50 ranked opponents",
            "implementation": "Join with ordinals, filter opponent rank <= 50, count wins",
            "expected_value": "Quality of victories matters more than quantity",
            "difficulty": "medium"
        },
        {
            "name": "four_factors_eFG",
            "description": "Effective field goal percentage: (FGM + 0.5 * FG3M) / FGA",
            "implementation": "(totalFGM + 0.5 * totalFG3M) / totalFGA",
            "expected_value": "Better shooting efficiency metric than raw FG%",
            "difficulty": "easy"
        },
        {
            "name": "four_factors_TOV",
            "description": "Turnover percentage: TOV / (FGA + 0.44 * FTA + TOV)",
            "implementation": "totalTO / (totalFGA + 0.44 * totalFTA + totalTO)",
            "expected_value": "Ball security is crucial in tournament",
            "difficulty": "easy"
        },
        {
            "name": "four_factors_ORB",
            "description": "Offensive rebounding percentage",
            "implementation": "OR / (OR + Opp_DR)",
            "expected_value": "Second chance points matter",
            "difficulty": "easy"
        },
        {
            "name": "pythagorean_wins",
            "description": "Expected wins based on points scored/allowed",
            "implementation": "wins_expected = games * (pts^13.91 / (pts^13.91 + opp_pts^13.91))",
            "expected_value": "May identify over/under-performing teams",
            "difficulty": "medium"
        },
        {
            "name": "conference_strength",
            "description": "Average SRS of teams in same conference",
            "implementation": "Group by conference, calculate mean SRS",
            "expected_value": "Conference quality affects team development",
            "difficulty": "medium"
        },
        {
            "name": "seed_history_performance",
            "description": "Historical win rate for this seed number",
            "implementation": "Lookup table: seed 1 historically wins X%, seed 16 wins Y%",
            "expected_value": "Prior probabilities by seed",
            "difficulty": "easy"
        },
        {
            "name": "momentum_score",
            "description": "Weighted recent performance (last 10 games weighted higher)",
            "implementation": "Exponential weighting of recent game margins",
            "expected_value": "Recent form may predict tournament success",
            "difficulty": "medium"
        }
    ]

    return {
        "suggestion_count": len(suggestions),
        "suggestions": suggestions,
        "priority_order": [
            "four_factors_eFG",  # Easy, proven metric
            "close_game_win_pct",  # Easy, tournament-relevant
            "quality_wins",  # Medium, very predictive
            "momentum_score",  # Medium, captures recent form
            "pythagorean_wins"  # Medium, identifies luck
        ],
        "implementation_note": "Use create_custom_feature tool to implement these, "
                              "or ask ToolCreatorAgent to build more complex ones."
    }


def list_available_models() -> Dict[str, Any]:
    """
    List ML models available for experimentation.

    Returns:
        Dictionary with model information
    """
    models = {
        "currently_implemented": [
            {
                "name": "XGBoost",
                "type": "gradient_boosting",
                "pros": "Handles non-linear relationships, feature importance",
                "cons": "Can overfit, many hyperparameters",
                "hyperparameters": ["n_estimators", "max_depth", "learning_rate", "reg_alpha", "reg_lambda"]
            },
            {
                "name": "LogisticRegression",
                "type": "linear",
                "pros": "Interpretable, well-calibrated probabilities",
                "cons": "Assumes linear relationships",
                "hyperparameters": ["C", "penalty", "solver"]
            },
            {
                "name": "Stacking Ensemble",
                "type": "ensemble",
                "pros": "Combines strengths of multiple models",
                "cons": "Slower, more complex",
                "hyperparameters": ["base_models", "meta_learner"]
            }
        ],
        "available_to_try": [
            {
                "name": "RandomForest",
                "type": "ensemble",
                "pros": "Robust, handles non-linear, less overfitting than single trees",
                "cons": "Less interpretable than single model",
                "hyperparameters": ["n_estimators", "max_depth", "min_samples_split", "max_features"]
            },
            {
                "name": "GradientBoosting",
                "type": "gradient_boosting",
                "pros": "Sklearn native, good performance",
                "cons": "Slower than XGBoost",
                "hyperparameters": ["n_estimators", "max_depth", "learning_rate", "subsample"]
            },
            {
                "name": "SVM",
                "type": "kernel",
                "pros": "Good for high-dimensional data",
                "cons": "Slow on large datasets, needs scaling",
                "hyperparameters": ["C", "kernel", "gamma"]
            },
            {
                "name": "KNeighbors",
                "type": "instance_based",
                "pros": "Simple, no training phase",
                "cons": "Slow prediction, sensitive to scale",
                "hyperparameters": ["n_neighbors", "weights", "metric"]
            },
            {
                "name": "NeuralNetwork",
                "type": "deep_learning",
                "pros": "Can learn complex patterns",
                "cons": "Needs lots of data, hard to tune",
                "hyperparameters": ["hidden_layers", "activation", "learning_rate", "dropout"]
            },
            {
                "name": "CatBoost",
                "type": "gradient_boosting",
                "pros": "Handles categorical features natively",
                "cons": "Requires additional library",
                "hyperparameters": ["iterations", "depth", "learning_rate"]
            },
            {
                "name": "LightGBM",
                "type": "gradient_boosting",
                "pros": "Fast, memory efficient",
                "cons": "Requires additional library",
                "hyperparameters": ["n_estimators", "num_leaves", "learning_rate"]
            }
        ],
        "ensemble_strategies": [
            "Voting (hard/soft)",
            "Stacking with meta-learner",
            "Weighted averaging",
            "Blending",
            "Bagging"
        ],
        "recommendation": "Try RandomForest and GradientBoosting as alternatives. "
                         "Consider neural network if dataset is large enough. "
                         "Ensemble of top 3 models often works best."
    }

    return models


# ============================================================================
# EXPERIMENTAL MODEL FUNCTIONS
# ============================================================================

# Store for experiment results
_experiment_results = {}


def train_custom_model(
    model_type: str,
    hyperparameters: Optional[Dict] = None,
    use_feature_selection: bool = True
) -> Dict[str, Any]:
    """
    Train a model with custom configuration.

    Args:
        model_type: Type of model to train
        hyperparameters: Custom hyperparameters
        use_feature_selection: Whether to use RFECV

    Returns:
        Dictionary with training results
    """
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler

    data = get_data_instance()

    if not hasattr(data, 'xTrain') or data.xTrain is None:
        return {"error": "Training data not loaded. Run load_training_data first."}

    hyperparameters = hyperparameters or {}

    # Model factory
    model_classes = {
        "xgboost": lambda: __import__('xgboost').XGBClassifier(
            objective='binary:logistic',
            n_estimators=hyperparameters.get('n_estimators', 100),
            max_depth=hyperparameters.get('max_depth', 5),
            learning_rate=hyperparameters.get('learning_rate', 0.1),
            reg_alpha=hyperparameters.get('reg_alpha', 0.5),
            reg_lambda=hyperparameters.get('reg_lambda', 1.0),
            random_state=42
        ),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=hyperparameters.get('n_estimators', 100),
            max_depth=hyperparameters.get('max_depth', 10),
            min_samples_split=hyperparameters.get('min_samples_split', 2),
            random_state=42
        ),
        "gradient_boosting": lambda: GradientBoostingClassifier(
            n_estimators=hyperparameters.get('n_estimators', 100),
            max_depth=hyperparameters.get('max_depth', 5),
            learning_rate=hyperparameters.get('learning_rate', 0.1),
            random_state=42
        ),
        "svm": lambda: SVC(
            C=hyperparameters.get('C', 1.0),
            kernel=hyperparameters.get('kernel', 'rbf'),
            probability=True,
            random_state=42
        ),
        "knn": lambda: KNeighborsClassifier(
            n_neighbors=hyperparameters.get('n_neighbors', 5),
            weights=hyperparameters.get('weights', 'uniform')
        ),
        "neural_net": lambda: MLPClassifier(
            hidden_layer_sizes=hyperparameters.get('hidden_layers', (100, 50)),
            activation=hyperparameters.get('activation', 'relu'),
            learning_rate_init=hyperparameters.get('learning_rate', 0.001),
            max_iter=500,
            random_state=42
        )
    }

    if model_type not in model_classes:
        return {"error": f"Unknown model type: {model_type}. Available: {list(model_classes.keys())}"}

    try:
        X, y = data.xTrain, data.yTrain

        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Create model
        model = model_classes[model_type]()

        # Cross-validation
        cv_accuracy = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')
        cv_precision = cross_val_score(model, X_scaled, y, cv=5, scoring='precision')
        cv_f1 = cross_val_score(model, X_scaled, y, cv=5, scoring='f1')

        # Train on full data
        model.fit(X_scaled, y)

        return {
            "status": "success",
            "model_type": model_type,
            "hyperparameters": hyperparameters,
            "cv_accuracy": {
                "mean": float(cv_accuracy.mean()),
                "std": float(cv_accuracy.std()),
                "scores": cv_accuracy.tolist()
            },
            "cv_precision": {
                "mean": float(cv_precision.mean()),
                "std": float(cv_precision.std())
            },
            "cv_f1": {
                "mean": float(cv_f1.mean()),
                "std": float(cv_f1.std())
            }
        }
    except Exception as e:
        return {"error": str(e)}


def create_custom_feature(
    feature_name: str,
    formula: str,
    description: str = ""
) -> Dict[str, Any]:
    """
    Create a new feature from existing data columns.

    Args:
        feature_name: Name for the new feature
        formula: Python expression using existing feature names
        description: Description of what this feature represents

    Returns:
        Dictionary with creation results
    """
    data = get_data_instance()

    if not hasattr(data, 'xTrain') or data.xTrain is None:
        return {"error": "Training data not loaded."}

    feature_names = [
        'numWins', 'avgPoss', 'totalPointsPerPoss', 'totalOppPointsPerPoss',
        'totalfgmPerPoss', 'totalOppFgmPerPoss', 'totalfgaPerPoss', 'totalOppFgaPerPoss',
        'totalfgm3PerPoss', 'totalOppFgm3PerPoss', 'totalfga3PerPoss', 'totalOppFga3PerPoss',
        'totalftmPerPoss', 'totalOppFtmPerPoss', 'totalftaPerPoss', 'totalOppFtaPerPoss',
        'totalorPerPoss', 'totalOppOrPerPoss', 'totaldrPerPoss', 'totalOppDrPerPoss',
        'totalastPerPoss', 'totalOppAstPerPoss', 'totaltoPerPoss', 'totalOppToPerPoss',
        'totalstlPerPoss', 'totalOppStlPerPoss', 'totalblkPerPoss', 'totalOppBlkPerPoss',
        'totalpfPerPoss', 'totalOppPfPerPoss', 'totalDrEff', 'totalOrEff',
        'totalBlkEff', 'totalOppBlkEff', 'stlPerDr', 'oppStlPerDr',
        'Power6Conference', 'tournamentSeed', 'ord_rank', 'TourneyAppearances',
        'sos', 'srs', 'Quality_G_Count', 'Quality_F_Count', 'home'
    ]

    try:
        # Create a DataFrame with named columns
        df = pd.DataFrame(data.xTrain, columns=feature_names[:data.xTrain.shape[1]])

        # Evaluate the formula
        new_feature = df.eval(formula)

        # Add to training data
        new_X = np.column_stack([data.xTrain, new_feature.values])
        data.xTrain = new_X

        return {
            "status": "success",
            "feature_name": feature_name,
            "formula": formula,
            "description": description,
            "new_shape": new_X.shape,
            "sample_values": new_feature.head(10).tolist(),
            "statistics": {
                "mean": float(new_feature.mean()),
                "std": float(new_feature.std()),
                "min": float(new_feature.min()),
                "max": float(new_feature.max())
            }
        }
    except Exception as e:
        return {"error": f"Failed to create feature: {str(e)}"}


def test_feature_importance(feature_indices: List[int]) -> Dict[str, Any]:
    """
    Test the importance of specific features.

    Args:
        feature_indices: List of feature indices to test

    Returns:
        Dictionary with importance analysis
    """
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler

    data = get_data_instance()

    if not hasattr(data, 'xTrain') or data.xTrain is None:
        return {"error": "Training data not loaded."}

    try:
        X, y = data.xTrain, data.yTrain
        scaler = StandardScaler()

        # Test with all features
        X_scaled = scaler.fit_transform(X)
        model = __import__('xgboost').XGBClassifier(n_estimators=50, max_depth=3, random_state=42)
        baseline_score = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy').mean()

        # Test without selected features
        X_reduced = np.delete(X, feature_indices, axis=1)
        X_reduced_scaled = StandardScaler().fit_transform(X_reduced)
        reduced_score = cross_val_score(model, X_reduced_scaled, y, cv=5, scoring='accuracy').mean()

        # Test with only selected features
        X_selected = X[:, feature_indices]
        X_selected_scaled = StandardScaler().fit_transform(X_selected)
        selected_score = cross_val_score(model, X_selected_scaled, y, cv=5, scoring='accuracy').mean()

        importance_score = baseline_score - reduced_score

        return {
            "feature_indices": feature_indices,
            "baseline_accuracy": float(baseline_score),
            "without_features_accuracy": float(reduced_score),
            "only_these_features_accuracy": float(selected_score),
            "importance_score": float(importance_score),
            "interpretation": "Positive importance means features help. "
                            f"Removing them drops accuracy by {importance_score:.4f}"
        }
    except Exception as e:
        return {"error": str(e)}


def run_experiment(
    experiment_name: str,
    configurations: List[Dict]
) -> Dict[str, Any]:
    """
    Run a controlled experiment comparing configurations.

    Args:
        experiment_name: Name for this experiment
        configurations: List of config dicts with 'model_type' and 'hyperparameters'

    Returns:
        Dictionary with experiment results
    """
    global _experiment_results

    results = []
    for i, config in enumerate(configurations):
        model_type = config.get('model_type', 'xgboost')
        hyperparameters = config.get('hyperparameters', {})

        result = train_custom_model(model_type, hyperparameters)
        result['config_index'] = i
        result['config'] = config
        results.append(result)

    # Find best
    successful = [r for r in results if r.get('status') == 'success']
    if successful:
        best = max(successful, key=lambda x: x['cv_accuracy']['mean'])
        best_config = best['config']
        best_accuracy = best['cv_accuracy']['mean']
    else:
        best_config = None
        best_accuracy = 0

    experiment_result = {
        "experiment_name": experiment_name,
        "num_configurations": len(configurations),
        "results": results,
        "best_config": best_config,
        "best_accuracy": best_accuracy,
        "timestamp": str(datetime.now())
    }

    _experiment_results[experiment_name] = experiment_result

    return experiment_result


def get_experiment_results() -> Dict[str, Any]:
    """
    Get results from previous experiments.

    Returns:
        Dictionary with all experiment results
    """
    global _experiment_results
    return {
        "experiments": list(_experiment_results.keys()),
        "results": _experiment_results
    }


# Import datetime for experiments
from datetime import datetime

# ============================================================================
# METRICS TRACKING AND VISUALIZATION
# ============================================================================

class MetricsTracker:
    """
    Track metrics across iterations for visualization and analysis.

    This class maintains a history of all metrics recorded during the pipeline
    and provides methods to visualize and analyze improvement over time.
    """

    def __init__(self):
        self.history = []
        self.experiments = {}

    def record_iteration(
        self,
        iteration: int,
        accuracy: float,
        precision: float = None,
        recall: float = None,
        f1: float = None,
        brier_score: float = None,
        model_type: str = None,
        features_used: int = None,
        config: Dict = None,
        notes: str = None
    ):
        """Record metrics for an iteration."""
        record = {
            "iteration": iteration,
            "timestamp": datetime.now().isoformat(),
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "brier_score": brier_score,
            "model_type": model_type,
            "features_used": features_used,
            "config": config,
            "notes": notes
        }
        self.history.append(record)
        return record

    def get_history(self) -> List[Dict]:
        """Get full metrics history."""
        return self.history

    def get_best_iteration(self, metric: str = "accuracy") -> Dict:
        """Get the iteration with the best value for a given metric."""
        if not self.history:
            return None
        valid = [h for h in self.history if h.get(metric) is not None]
        if not valid:
            return None
        return max(valid, key=lambda x: x[metric])

    def get_improvement_trend(self, metric: str = "accuracy") -> Dict:
        """Analyze improvement trend for a metric."""
        if len(self.history) < 2:
            return {"trend": "insufficient_data", "iterations": len(self.history)}

        values = [h.get(metric) for h in self.history if h.get(metric) is not None]
        if len(values) < 2:
            return {"trend": "insufficient_data", "valid_values": len(values)}

        # Calculate improvement
        first_value = values[0]
        last_value = values[-1]
        best_value = max(values)

        # Check for convergence (no improvement in last N iterations)
        recent_values = values[-3:] if len(values) >= 3 else values
        recent_std = np.std(recent_values) if len(recent_values) > 1 else 0
        is_converged = recent_std < 0.005  # Less than 0.5% variation

        return {
            "trend": "improving" if last_value > first_value else "declining",
            "first_value": first_value,
            "last_value": last_value,
            "best_value": best_value,
            "total_improvement": last_value - first_value,
            "improvement_rate": (last_value - first_value) / len(values),
            "is_converged": is_converged,
            "recent_std": float(recent_std),
            "iterations": len(values)
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert history to a pandas DataFrame."""
        return pd.DataFrame(self.history)

    def save_to_file(self, filepath: str):
        """Save metrics history to a JSON file."""
        import json
        with open(filepath, 'w') as f:
            json.dump({
                "history": self.history,
                "experiments": self.experiments
            }, f, indent=2, default=str)

    def load_from_file(self, filepath: str):
        """Load metrics history from a JSON file."""
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.history = data.get("history", [])
            self.experiments = data.get("experiments", {})


# Global metrics tracker instance
_metrics_tracker = MetricsTracker()


def get_metrics_tracker() -> MetricsTracker:
    """Get the global metrics tracker instance."""
    global _metrics_tracker
    return _metrics_tracker


def reset_metrics_tracker():
    """Reset the global metrics tracker."""
    global _metrics_tracker
    _metrics_tracker = MetricsTracker()


def record_metrics(
    iteration: int,
    accuracy: float,
    precision: float = None,
    recall: float = None,
    f1: float = None,
    brier_score: float = None,
    model_type: str = None,
    features_used: int = None,
    config: Dict = None,
    notes: str = None
) -> Dict[str, Any]:
    """
    Record metrics for the current iteration.

    Args:
        iteration: Iteration number
        accuracy: Model accuracy
        precision: Optional precision score
        recall: Optional recall score
        f1: Optional F1 score
        brier_score: Optional Brier score (for calibration)
        model_type: Type of model used
        features_used: Number of features used
        config: Optional configuration dict
        notes: Optional notes about this iteration

    Returns:
        Dictionary with recorded metrics
    """
    tracker = get_metrics_tracker()
    record = tracker.record_iteration(
        iteration=iteration,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        brier_score=brier_score,
        model_type=model_type,
        features_used=features_used,
        config=config,
        notes=notes
    )
    return {
        "status": "success",
        "record": record,
        "total_iterations": len(tracker.history)
    }


def get_metrics_history() -> Dict[str, Any]:
    """
    Get the full metrics history.

    Returns:
        Dictionary with metrics history and summary statistics
    """
    tracker = get_metrics_tracker()
    history = tracker.get_history()

    if not history:
        return {"status": "empty", "message": "No metrics recorded yet"}

    # Extract key metrics for summary
    accuracies = [h.get("accuracy") for h in history if h.get("accuracy") is not None]

    return {
        "status": "success",
        "total_iterations": len(history),
        "history": history,
        "summary": {
            "best_accuracy": max(accuracies) if accuracies else None,
            "worst_accuracy": min(accuracies) if accuracies else None,
            "average_accuracy": sum(accuracies) / len(accuracies) if accuracies else None,
            "improvement": accuracies[-1] - accuracies[0] if len(accuracies) > 1 else 0
        }
    }


def check_convergence(
    patience: int = 3,
    min_improvement: float = 0.005,
    metric: str = "accuracy"
) -> Dict[str, Any]:
    """
    Check if the model has converged (no significant improvement in recent iterations).

    Args:
        patience: Number of iterations to look back
        min_improvement: Minimum improvement to consider (default 0.5%)
        metric: Metric to check for convergence

    Returns:
        Dictionary with convergence status and analysis
    """
    tracker = get_metrics_tracker()
    history = tracker.get_history()

    if len(history) < patience:
        return {
            "converged": False,
            "reason": f"Not enough iterations ({len(history)} < {patience})",
            "should_continue": True
        }

    # Get recent metric values
    recent = history[-patience:]
    values = [h.get(metric) for h in recent if h.get(metric) is not None]

    if len(values) < patience:
        return {
            "converged": False,
            "reason": f"Not enough valid {metric} values in recent history",
            "should_continue": True
        }

    # Check for improvement
    best_recent = max(values)
    best_before = max(h.get(metric, 0) for h in history[:-patience] if h.get(metric) is not None) if len(history) > patience else 0
    improvement = best_recent - best_before

    # Check for plateau (low variance in recent iterations)
    recent_std = np.std(values)
    is_plateau = recent_std < min_improvement

    # Check if best is recent (still improving)
    all_values = [h.get(metric) for h in history if h.get(metric) is not None]
    best_overall = max(all_values)
    best_is_recent = best_recent >= best_overall

    converged = is_plateau and not best_is_recent

    return {
        "converged": converged,
        "is_plateau": is_plateau,
        "recent_std": float(recent_std),
        "recent_best": float(best_recent),
        "overall_best": float(best_overall),
        "improvement_from_before": float(improvement),
        "best_is_recent": best_is_recent,
        "should_continue": not converged and improvement >= -min_improvement,
        "recommendation": (
            "Model has converged - consider stopping" if converged
            else "Model is still improving - continue training" if improvement > min_improvement
            else "Model is plateauing - try different approach or stop"
        )
    }


def plot_metrics_history(
    metrics: List[str] = None,
    save_path: str = None,
    show_annotations: bool = True
) -> Dict[str, Any]:
    """
    Plot metrics history over iterations.

    Args:
        metrics: List of metrics to plot (default: accuracy, f1)
        save_path: Optional path to save the plot
        show_annotations: Whether to annotate best points

    Returns:
        Dictionary with plot information and file path if saved
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        return {"error": "matplotlib not installed. Install with: pip install matplotlib"}

    tracker = get_metrics_tracker()
    history = tracker.get_history()

    if not history:
        return {"error": "No metrics recorded yet"}

    metrics = metrics or ["accuracy", "f1"]

    # Create figure
    fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 4 * len(metrics)), squeeze=False)

    iterations = [h["iteration"] for h in history]

    for idx, metric in enumerate(metrics):
        ax = axes[idx, 0]
        values = [h.get(metric) for h in history]

        # Filter out None values
        valid_points = [(i, v) for i, v in zip(iterations, values) if v is not None]
        if not valid_points:
            ax.set_title(f"{metric.title()} - No data")
            continue

        valid_iters, valid_values = zip(*valid_points)

        # Plot line
        ax.plot(valid_iters, valid_values, 'b-o', linewidth=2, markersize=8, label=metric)

        # Add annotations for best point
        if show_annotations and valid_values:
            best_idx = valid_values.index(max(valid_values))
            best_iter = valid_iters[best_idx]
            best_value = valid_values[best_idx]
            ax.annotate(
                f'Best: {best_value:.4f}',
                xy=(best_iter, best_value),
                xytext=(10, 10),
                textcoords='offset points',
                ha='left',
                fontsize=10,
                color='green',
                fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='green')
            )

        ax.set_xlabel('Iteration')
        ax.set_ylabel(metric.title())
        ax.set_title(f'{metric.title()} Over Iterations')
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()

    # Save plot
    if save_path is None:
        save_dir = Path(__file__).parent.parent / "plots"
        save_dir.mkdir(exist_ok=True)
        save_path = str(save_dir / f"metrics_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    return {
        "status": "success",
        "plot_saved_to": save_path,
        "metrics_plotted": metrics,
        "iterations": len(history)
    }


def plot_experiment_comparison(
    experiment_names: List[str] = None,
    metric: str = "accuracy",
    save_path: str = None
) -> Dict[str, Any]:
    """
    Compare metrics across different experiment configurations.

    Args:
        experiment_names: Names of experiments to compare (default: all)
        metric: Metric to compare
        save_path: Optional path to save the plot

    Returns:
        Dictionary with comparison results and plot path
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return {"error": "matplotlib not installed"}

    global _experiment_results

    if not _experiment_results:
        return {"error": "No experiments recorded yet"}

    experiments = experiment_names or list(_experiment_results.keys())

    # Collect data for comparison
    comparison_data = []
    for exp_name in experiments:
        if exp_name not in _experiment_results:
            continue
        exp = _experiment_results[exp_name]
        for result in exp.get("results", []):
            if result.get("status") == "success":
                cv_data = result.get(f"cv_{metric}", {})
                comparison_data.append({
                    "experiment": exp_name,
                    "config": str(result.get("config", {})),
                    "mean": cv_data.get("mean", 0),
                    "std": cv_data.get("std", 0)
                })

    if not comparison_data:
        return {"error": "No valid experiment data found"}

    # Create bar chart
    fig, ax = plt.subplots(figsize=(12, 6))

    x = range(len(comparison_data))
    means = [d["mean"] for d in comparison_data]
    stds = [d["std"] for d in comparison_data]
    labels = [f"{d['experiment']}\n{d['config'][:30]}..." for d in comparison_data]

    bars = ax.bar(x, means, yerr=stds, capsize=5, alpha=0.7)

    # Color the best bar differently
    best_idx = means.index(max(means))
    bars[best_idx].set_color('green')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel(f'{metric.title()} Score')
    ax.set_title(f'Experiment Comparison - {metric.title()}')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save plot
    if save_path is None:
        save_dir = Path(__file__).parent.parent / "plots"
        save_dir.mkdir(exist_ok=True)
        save_path = str(save_dir / f"experiment_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    return {
        "status": "success",
        "plot_saved_to": save_path,
        "experiments_compared": experiments,
        "best_config": comparison_data[best_idx] if comparison_data else None,
        "comparison_data": comparison_data
    }


def generate_progress_report() -> Dict[str, Any]:
    """
    Generate a comprehensive progress report of the training pipeline.

    Returns:
        Dictionary with detailed progress analysis
    """
    tracker = get_metrics_tracker()
    history = tracker.get_history()

    if not history:
        return {"status": "empty", "message": "No progress recorded yet"}

    # Basic stats
    accuracies = [h.get("accuracy") for h in history if h.get("accuracy") is not None]
    f1_scores = [h.get("f1") for h in history if h.get("f1") is not None]

    # Analyze trend
    trend = tracker.get_improvement_trend("accuracy")

    # Get convergence status
    convergence = check_convergence()

    # Get best iteration
    best = tracker.get_best_iteration("accuracy")

    report = {
        "status": "success",
        "total_iterations": len(history),
        "metrics_summary": {
            "accuracy": {
                "current": accuracies[-1] if accuracies else None,
                "best": max(accuracies) if accuracies else None,
                "worst": min(accuracies) if accuracies else None,
                "average": sum(accuracies) / len(accuracies) if accuracies else None,
                "improvement": accuracies[-1] - accuracies[0] if len(accuracies) > 1 else 0
            },
            "f1": {
                "current": f1_scores[-1] if f1_scores else None,
                "best": max(f1_scores) if f1_scores else None,
                "average": sum(f1_scores) / len(f1_scores) if f1_scores else None
            } if f1_scores else None
        },
        "trend_analysis": trend,
        "convergence_status": convergence,
        "best_iteration": best,
        "recommendations": []
    }

    # Generate recommendations
    if convergence.get("converged"):
        report["recommendations"].append("Model has converged - stopping is recommended")
    elif trend.get("trend") == "declining":
        report["recommendations"].append("Model performance is declining - review recent changes")
    elif trend.get("is_converged"):
        report["recommendations"].append("Model is plateauing - try different approach (features, model type, hyperparameters)")
    else:
        report["recommendations"].append("Model is still improving - continue training")

    if accuracies and max(accuracies) < 0.65:
        report["recommendations"].append("Consider engineering more predictive features")

    return report


def save_metrics_report(filepath: str = None) -> Dict[str, Any]:
    """
    Save a comprehensive metrics report to a file.

    Args:
        filepath: Path to save the report (default: auto-generated)

    Returns:
        Dictionary with save status and file path
    """
    tracker = get_metrics_tracker()

    if filepath is None:
        report_dir = Path(__file__).parent.parent / "reports"
        report_dir.mkdir(exist_ok=True)
        filepath = str(report_dir / f"metrics_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    report = generate_progress_report()
    report["raw_history"] = tracker.get_history()

    import json
    with open(filepath, 'w') as f:
        json.dump(report, f, indent=2, default=str)

    return {
        "status": "success",
        "report_saved_to": filepath,
        "iterations_recorded": len(tracker.get_history())
    }
