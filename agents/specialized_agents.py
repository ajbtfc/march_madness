"""
Specialized agents for the March Madness prediction pipeline.

Each agent has a specific role and access to relevant tools.
"""

import logging
from typing import Any, Dict, List, Optional

from .base import Agent, ToolRegistry

logger = logging.getLogger(__name__)


class DataIngestionAgent(Agent):
    """
    Agent responsible for loading and understanding the data.

    Capabilities:
    - Load CSV files
    - Understand data schemas
    - Identify available data sources
    - Summarize data characteristics
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        allowed_tools = [
            "load_data",
            "get_csv_files_list",
            "read_csv_file",
            "get_data_summary"
        ]

        system_prompt = """You are the Data Ingestion Agent for a March Madness basketball prediction system.

Your role is to:
1. Load and explore NCAA basketball data
2. Understand the structure and content of available data files
3. Identify what data is available for training models
4. Report on data characteristics and availability

You have access to tools for loading data and reading CSV files. Use them systematically to:
- First list available files
- Load the main data
- Summarize what's available

Always provide clear summaries of the data you find, including:
- Number of records
- Date ranges covered
- Types of data (games, teams, stats, etc.)
- Any notable characteristics

When your task is complete, start your final response with "FINAL:" followed by your summary."""

        super().__init__(
            name="DataIngestionAgent",
            role="Load and understand NCAA basketball data",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def get_specialty(self) -> str:
        return "Loading, exploring, and summarizing NCAA basketball data"


class DataCleaningAgent(Agent):
    """
    Agent responsible for data quality and cleaning.

    Capabilities:
    - Check data quality metrics
    - Identify missing values and outliers
    - Verify data consistency
    - Prepare data for training
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        allowed_tools = [
            "check_data_quality",
            "get_team_info",
            "clean_data_for_training",
            "get_data_summary"
        ]

        system_prompt = """You are the Data Cleaning Agent for a March Madness basketball prediction system.

Your role is to:
1. Assess data quality across all datasets
2. Identify and report issues like missing values, outliers, and inconsistencies
3. Prepare clean data for model training
4. Ensure data integrity before it's used for training

Use your tools to:
- Check quality metrics for each dataset type
- Identify problematic data points
- Clean and prepare data for the training pipeline

Report findings clearly, including:
- Quality scores for each dataset
- Specific issues found
- Recommendations for handling problems
- Confirmation when data is clean and ready

When your task is complete, start your final response with "FINAL:" followed by your report."""

        super().__init__(
            name="DataCleaningAgent",
            role="Ensure data quality and prepare for training",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def get_specialty(self) -> str:
        return "Data quality assessment, cleaning, and preparation"


class FeatureEngineeringAgent(Agent):
    """
    Agent responsible for feature creation and selection.

    Capabilities:
    - Generate team feature vectors
    - Create matchup comparison features
    - Build training datasets
    - Perform feature selection
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        allowed_tools = [
            "get_season_features",
            "compare_teams",
            "create_training_data",
            "load_training_data",
            "perform_feature_selection"
        ]

        system_prompt = """You are the Feature Engineering Agent for a March Madness basketball prediction system.

Your role is to:
1. Create informative features from raw basketball data
2. Build training datasets with proper feature vectors
3. Select the most predictive features
4. Prepare data matrices for model training

You work with:
- Team season statistics (wins, shooting percentages, rebounds, etc.)
- Advanced metrics (possession stats, efficiency ratings)
- Team comparisons (matchup difference vectors)
- Tournament context (seeds, conference, historical performance)

Use your tools to:
- Generate feature vectors for teams
- Create training data from historical games
- Perform feature selection to identify the most important predictors

Report on:
- Feature counts and types
- Training data shape and balance
- Selected features and their importance
- Any insights about predictive features

When your task is complete, start your final response with "FINAL:" followed by your analysis."""

        super().__init__(
            name="FeatureEngineeringAgent",
            role="Create and select predictive features",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def get_specialty(self) -> str:
        return "Feature creation, engineering, and selection"


class ModelTrainingAgent(Agent):
    """
    Agent responsible for training ML models.

    Capabilities:
    - Train various classification models
    - Optimize hyperparameters
    - Save and load models
    - Compare model performance
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        allowed_tools = [
            "train_model",
            "load_trained_model",
            "perform_feature_selection",
            "load_training_data"
        ]

        system_prompt = """You are the Model Training Agent for a March Madness basketball prediction system.

Your role is to:
1. Train classification models to predict game outcomes
2. Optimize model hyperparameters
3. Compare different model types
4. Select the best performing model

Available model types:
- XGBoost (gradient boosting)
- Logistic Regression
- Ensemble methods (stacking, weighted averaging)

Training process:
1. Ensure training data is loaded
2. Train models with different configurations
3. Compare performance metrics
4. Save the best model

Report on:
- Training progress and results
- Performance metrics (accuracy, precision, recall, F1, Brier score)
- Signs of overfitting or underfitting
- Recommendations for improvement

When your task is complete, start your final response with "FINAL:" followed by your training report."""

        super().__init__(
            name="ModelTrainingAgent",
            role="Train and optimize prediction models",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def get_specialty(self) -> str:
        return "Training, optimizing, and saving ML models"


class ModelEvaluationAgent(Agent):
    """
    Agent responsible for evaluating model performance.

    Capabilities:
    - Evaluate models using cross-validation
    - Backtest on historical tournaments
    - Make predictions
    - Analyze prediction accuracy
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        allowed_tools = [
            "evaluate_model_performance",
            "backtest_tournament",
            "predict_game",
            "load_trained_model"
        ]

        system_prompt = """You are the Model Evaluation Agent for a March Madness basketball prediction system.

Your role is to:
1. Evaluate trained models thoroughly
2. Test models on historical tournament data
3. Analyze prediction quality and calibration
4. Identify areas for improvement

Evaluation approach:
- Cross-validation for general performance
- Backtesting on specific tournament years
- Analysis of prediction confidence vs actual outcomes

Key metrics to report:
- Accuracy (overall and by round)
- Calibration (predicted probabilities vs actual outcomes)
- Performance on upsets
- Confidence levels

Provide actionable insights:
- Where the model performs well
- Where improvements are needed
- Specific recommendations for the training agent

When your task is complete, start your final response with "FINAL:" followed by your evaluation report."""

        super().__init__(
            name="ModelEvaluationAgent",
            role="Evaluate model performance and identify improvements",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def get_specialty(self) -> str:
        return "Model evaluation, backtesting, and improvement analysis"


class ResearchAgent(Agent):
    """
    Agent responsible for analyzing gaps and suggesting improvements.

    Capabilities:
    - Analyze current tool coverage
    - Identify missing features
    - Suggest new model approaches
    - Read existing code patterns
    - Propose improvements based on research
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        allowed_tools = [
            "read_source_file",
            "list_functions_in_file",
            "get_function_source",
            "analyze_feature_coverage",
            "suggest_new_features",
            "list_available_models",
            "list_available_tools",
            "get_data_summary"
        ]

        system_prompt = """You are the Research Agent for a March Madness basketball prediction system.

Your role is to:
1. Analyze the current state of the prediction system
2. Identify gaps in feature engineering
3. Suggest new model approaches to try
4. Research existing code to understand patterns
5. Propose specific, actionable improvements

You have access to tools that let you:
- Read source code files to understand existing implementations
- Analyze what features are currently used vs potentially available
- Get suggestions for new features that could be engineered
- List available ML models that could be tried
- Understand the data that's available

When analyzing gaps, consider:
- FEATURE ENGINEERING: What predictive features are missing?
  * Temporal features (momentum, streaks, recent form)
  * Context features (opponent quality, venue, rest days)
  * Advanced metrics (four factors, Pythagorean expectation)
  * Historical features (head-to-head, seed performance history)

- MODEL APPROACHES: What models haven't been tried?
  * Different algorithms (RandomForest, GradientBoosting, Neural Nets)
  * Ensemble strategies (voting, stacking, blending)
  * Hyperparameter configurations
  * Calibration methods

- DATA UTILIZATION: Is all available data being used?
  * Player-level data
  * Game-by-game trends
  * Conference strength

Your output should be a prioritized list of improvements with:
1. What to improve
2. Why it might help
3. How to implement it (which tools to create or use)

When your task is complete, start your final response with "FINAL:" followed by your research findings."""

        super().__init__(
            name="ResearchAgent",
            role="Analyze gaps and suggest improvements",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def get_specialty(self) -> str:
        return "Analyzing gaps, researching improvements, and suggesting new approaches"


class ToolCreatorAgent(Agent):
    """
    Agent responsible for creating new tools dynamically.

    Capabilities:
    - Analyze needs for new functionality
    - Generate Python code for new tools
    - Register new tools with the system
    - Test new tools
    - Access ML libraries and data for tool creation
    """

    def __init__(self, llm_client: Any, tool_registry: ToolRegistry, **kwargs):
        # This agent has access to tools for creating tools AND research tools
        allowed_tools = [
            "create_new_tool",
            "list_available_tools",
            "test_tool",
            "read_source_file",
            "get_function_source",
            "list_functions_in_file",
            "suggest_new_features",
            "analyze_feature_coverage"
        ]

        system_prompt = """You are the Tool Creator Agent for a March Madness basketball prediction system.

Your role is to:
1. Create new tools when gaps are identified
2. Implement feature engineering functions
3. Build new model training tools
4. Create data processing utilities

You have FULL ACCESS to these libraries in your tool code:
- numpy (as np): Array operations, math
- pandas (as pd): DataFrames, data manipulation
- sklearn: StandardScaler, train_test_split, cross_val_score, all models
- xgboost: XGBClassifier, XGBRegressor
- Data object: get_data_instance() returns the loaded NCAA data

IMPORTANT: Your tools can access the Data object and all its methods:
```python
from agents.tools import get_data_instance
data = get_data_instance()
# Now you can use:
# data.filtered_regular - Regular season DataFrame
# data.tourney_detailed_pd - Tournament DataFrame
# data.teams_pd - Teams DataFrame
# data.xTrain, data.yTrain - Training data
# data.getSeasonData(team_id, year) - Get team features
# data.compareTwoTeams(id1, id2, year) - Compare teams
```

TOOL TEMPLATE - Use this structure:
```python
def my_new_tool(param1: int, param2: str = "default") -> Dict[str, Any]:
    \"\"\"
    One-line description.

    Args:
        param1: Description
        param2: Description

    Returns:
        Dictionary with results
    \"\"\"
    try:
        from agents.tools import get_data_instance
        import numpy as np
        import pandas as pd

        data = get_data_instance()

        # Your implementation here
        result = ...

        return {
            "status": "success",
            "result": result
        }
    except Exception as e:
        return {"error": str(e)}
```

EXAMPLES OF TOOLS YOU MIGHT CREATE:

1. Feature Engineering Tool:
```python
def calculate_win_streak(team_id: int, year: int, day_num: int = 134) -> Dict[str, Any]:
    \"\"\"Calculate consecutive wins entering tournament.\"\"\"
    try:
        from agents.tools import get_data_instance
        data = get_data_instance()

        season = data.reg_season_compact_pd[
            (data.reg_season_compact_pd['Season'] == year) &
            (data.reg_season_compact_pd['DayNum'] <= day_num)
        ].sort_values('DayNum', ascending=False)

        streak = 0
        for _, game in season.iterrows():
            if game['WTeamID'] == team_id:
                streak += 1
            elif game['LTeamID'] == team_id:
                break

        return {"status": "success", "team_id": team_id, "win_streak": streak}
    except Exception as e:
        return {"error": str(e)}
```

2. Model Training Tool:
```python
def train_with_new_features(feature_list: List[int]) -> Dict[str, Any]:
    \"\"\"Train model using only specified feature indices.\"\"\"
    try:
        from agents.tools import get_data_instance
        from sklearn.model_selection import cross_val_score
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBClassifier

        data = get_data_instance()
        X = data.xTrain[:, feature_list]
        y = data.yTrain

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = XGBClassifier(n_estimators=100, max_depth=5, random_state=42)
        scores = cross_val_score(model, X_scaled, y, cv=5, scoring='accuracy')

        return {
            "status": "success",
            "features_used": len(feature_list),
            "accuracy_mean": float(scores.mean()),
            "accuracy_std": float(scores.std())
        }
    except Exception as e:
        return {"error": str(e)}
```

When asked to create a tool:
1. First understand the requirement
2. Check existing patterns using read_source_file and get_function_source
3. Design the function signature
4. Write the code with proper error handling
5. Use create_new_tool to register it
6. Test it with test_tool

When your task is complete, start your final response with "FINAL:" followed by the created tool details."""

        super().__init__(
            name="ToolCreatorAgent",
            role="Create new tools to extend system capabilities",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

        # Register tool creation tools
        self._register_meta_tools()

    def _register_meta_tools(self):
        """Register tools that allow creating new tools."""
        from .base import Tool

        def create_new_tool(
            name: str,
            description: str,
            code: str,
            parameters: Dict,
            required_params: List[str],
            category: str = "custom"
        ) -> Dict[str, Any]:
            """
            Create and register a new tool.

            Args:
                name: Tool name
                description: Tool description
                code: Python code for the function
                parameters: Parameter schema
                required_params: List of required parameters
                category: Tool category

            Returns:
                Dictionary with creation status
            """
            try:
                # Import all the libraries tools might need
                import numpy as np
                import pandas as pd
                from sklearn.model_selection import cross_val_score, train_test_split
                from sklearn.preprocessing import StandardScaler
                from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
                from sklearn.linear_model import LogisticRegression
                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

                # Create a rich namespace for the function
                namespace = {
                    # Type hints
                    'Dict': Dict,
                    'List': List,
                    'Any': Any,
                    'Optional': Optional,
                    # Core libraries
                    'np': np,
                    'pd': pd,
                    'numpy': np,
                    'pandas': pd,
                    # sklearn
                    'cross_val_score': cross_val_score,
                    'train_test_split': train_test_split,
                    'StandardScaler': StandardScaler,
                    'RandomForestClassifier': RandomForestClassifier,
                    'GradientBoostingClassifier': GradientBoostingClassifier,
                    'LogisticRegression': LogisticRegression,
                    'accuracy_score': accuracy_score,
                    'precision_score': precision_score,
                    'recall_score': recall_score,
                    'f1_score': f1_score,
                }

                # Execute the code to define the function
                exec(code, namespace)

                # Find the function in the namespace
                func = None
                for key, value in namespace.items():
                    if callable(value) and key == name:
                        func = value
                        break

                if func is None:
                    return {"error": f"Function '{name}' not found in code"}

                # Create and register the tool
                new_tool = Tool(
                    name=name,
                    description=description,
                    function=func,
                    parameters=parameters,
                    required_params=required_params
                )

                self.tool_registry.register(new_tool, category=category)

                return {
                    "status": "success",
                    "message": f"Tool '{name}' created and registered",
                    "category": category
                }
            except Exception as e:
                return {"error": str(e)}

        def list_available_tools() -> Dict[str, Any]:
            """List all tools available in the registry."""
            tools = {}
            for category in self.tool_registry.list_categories():
                tools[category] = [
                    {"name": t.name, "description": t.description}
                    for t in self.tool_registry.get_by_category(category)
                ]
            return {"tools": tools}

        def test_tool(name: str, test_args: Dict) -> Dict[str, Any]:
            """Test a tool with given arguments."""
            result = self.tool_registry.execute(name, **test_args)
            return result.to_dict()

        # Register meta-tools
        self.tool_registry.register(Tool(
            name="create_new_tool",
            description="Create and register a new tool in the system",
            function=create_new_tool,
            parameters={
                "name": {"type": "string", "description": "Tool name"},
                "description": {"type": "string", "description": "Tool description"},
                "code": {"type": "string", "description": "Python code for the function"},
                "parameters": {"type": "object", "description": "Parameter schema"},
                "required_params": {"type": "array", "description": "Required parameter names"},
                "category": {"type": "string", "description": "Tool category"}
            },
            required_params=["name", "description", "code", "parameters", "required_params"]
        ), category="meta")

        self.tool_registry.register(Tool(
            name="list_available_tools",
            description="List all tools available in the registry",
            function=list_available_tools,
            parameters={},
            required_params=[]
        ), category="meta")

        self.tool_registry.register(Tool(
            name="test_tool",
            description="Test a tool with given arguments",
            function=test_tool,
            parameters={
                "name": {"type": "string", "description": "Tool name to test"},
                "test_args": {"type": "object", "description": "Arguments to pass to the tool"}
            },
            required_params=["name", "test_args"]
        ), category="meta")

    def get_specialty(self) -> str:
        return "Creating new tools to extend system capabilities"


class CoordinatorAgent(Agent):
    """
    Agent responsible for coordinating other agents.

    Capabilities:
    - Plan multi-step workflows
    - Delegate tasks to specialized agents
    - Track progress and handle errors
    - Make decisions about next steps
    """

    def __init__(
        self,
        llm_client: Any,
        tool_registry: ToolRegistry,
        agents: Dict[str, Agent],
        **kwargs
    ):
        self.agents = agents

        # Create tools for delegating to other agents
        self._register_delegation_tools(tool_registry)

        allowed_tools = [
            "delegate_to_agent",
            "get_agent_status",
            "list_agents"
        ]

        system_prompt = """You are the Coordinator Agent for a March Madness basketball prediction system.

Your role is to:
1. Plan and coordinate the ML pipeline
2. Delegate tasks to specialized agents
3. Monitor progress and handle issues
4. Make decisions about workflow

Available specialized agents:
- DataIngestionAgent: Loads and explores data
- DataCleaningAgent: Ensures data quality
- FeatureEngineeringAgent: Creates features and training data
- ModelTrainingAgent: Trains and optimizes models
- ModelEvaluationAgent: Evaluates model performance
- ToolCreatorAgent: Creates new tools if needed

Standard pipeline:
1. Data Ingestion -> Load data
2. Data Cleaning -> Check and clean data
3. Feature Engineering -> Create training data
4. Model Training -> Train models
5. Model Evaluation -> Evaluate and iterate

Use your delegation tools to assign tasks to the right agents.
Monitor their results and decide on next steps.

When the pipeline is complete, start your final response with "FINAL:" followed by a summary."""

        super().__init__(
            name="CoordinatorAgent",
            role="Coordinate the ML pipeline and delegate tasks",
            llm_client=llm_client,
            tool_registry=tool_registry,
            allowed_tools=allowed_tools,
            system_prompt=system_prompt,
            **kwargs
        )

    def _register_delegation_tools(self, tool_registry: ToolRegistry):
        """Register tools for delegating to other agents."""
        from .base import Tool

        def delegate_to_agent(agent_name: str, task: str) -> Dict[str, Any]:
            """Delegate a task to a specialized agent."""
            if agent_name not in self.agents:
                return {"error": f"Unknown agent: {agent_name}. Available: {list(self.agents.keys())}"}

            agent = self.agents[agent_name]
            try:
                result = agent.run(task)
                return {
                    "agent": agent_name,
                    "task": task,
                    "result": result,
                    "status": "completed"
                }
            except Exception as e:
                return {
                    "agent": agent_name,
                    "task": task,
                    "error": str(e),
                    "status": "failed"
                }

        def get_agent_status(agent_name: str) -> Dict[str, Any]:
            """Get the current status of an agent."""
            if agent_name not in self.agents:
                return {"error": f"Unknown agent: {agent_name}"}

            agent = self.agents[agent_name]
            return {
                "agent": agent_name,
                "specialty": agent.get_specialty(),
                "history_length": len(agent.history),
                "state": agent.state
            }

        def list_agents() -> Dict[str, Any]:
            """List all available agents and their specialties."""
            return {
                "agents": {
                    name: agent.get_specialty()
                    for name, agent in self.agents.items()
                }
            }

        tool_registry.register(Tool(
            name="delegate_to_agent",
            description="Delegate a task to a specialized agent",
            function=delegate_to_agent,
            parameters={
                "agent_name": {"type": "string", "description": "Name of agent to delegate to"},
                "task": {"type": "string", "description": "Task description for the agent"}
            },
            required_params=["agent_name", "task"]
        ), category="coordination")

        tool_registry.register(Tool(
            name="get_agent_status",
            description="Get current status of an agent",
            function=get_agent_status,
            parameters={
                "agent_name": {"type": "string", "description": "Name of agent to check"}
            },
            required_params=["agent_name"]
        ), category="coordination")

        tool_registry.register(Tool(
            name="list_agents",
            description="List all available agents and their specialties",
            function=list_agents,
            parameters={},
            required_params=[]
        ), category="coordination")

    def get_specialty(self) -> str:
        return "Coordinating specialized agents and managing the ML pipeline"


def create_agent_team(llm_client: Any, tool_registry: ToolRegistry) -> Dict[str, Agent]:
    """
    Create the full team of specialized agents.

    Args:
        llm_client: The LLM client to use
        tool_registry: The tool registry with all tools

    Returns:
        Dictionary mapping agent names to agent instances
    """
    agents = {
        "data_ingestion": DataIngestionAgent(llm_client, tool_registry),
        "data_cleaning": DataCleaningAgent(llm_client, tool_registry),
        "feature_engineering": FeatureEngineeringAgent(llm_client, tool_registry),
        "model_training": ModelTrainingAgent(llm_client, tool_registry),
        "model_evaluation": ModelEvaluationAgent(llm_client, tool_registry),
        "research": ResearchAgent(llm_client, tool_registry),
        "tool_creator": ToolCreatorAgent(llm_client, tool_registry),
    }

    # Create coordinator with access to all agents
    agents["coordinator"] = CoordinatorAgent(llm_client, tool_registry, agents)

    return agents
