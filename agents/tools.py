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

    return registry
