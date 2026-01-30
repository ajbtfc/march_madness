# March Madness Multi-Agent Prediction System

A team of AI agents that work together to build, train, and improve NCAA basketball
game prediction models. Designed to run on local LLMs via Ollama.

## Overview

This system uses multiple specialized agents that collaborate to:

1. **Data Ingestion** - Load and understand NCAA basketball data
2. **Data Cleaning** - Ensure data quality and prepare for training
3. **Feature Engineering** - Create predictive features from raw data
4. **Model Training** - Train and optimize ML models
5. **Model Evaluation** - Evaluate performance and identify improvements
6. **Research** - Analyze gaps and identify improvement opportunities
7. **Tool Creation** - Dynamically create new tools for feature engineering, models, etc.

### Self-Improving System

The key innovation is that the system can **identify gaps and create new tools** to fill them:

- **ResearchAgent** analyzes what features/models are being used vs what's possible
- **ToolCreatorAgent** has full access to numpy, pandas, sklearn, xgboost, and the Data object
- New tools are created, registered, tested, and used in subsequent iterations
- The system iterates until reaching target accuracy or max iterations

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Orchestrator                              │
│  (Manages pipeline, checkpointing, and agent coordination)       │
└─────────────────────────┬───────────────────────────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│ Data          │ │ Data          │ │ Feature       │
│ Ingestion     │ │ Cleaning      │ │ Engineering   │
│ Agent         │ │ Agent         │ │ Agent         │
└───────────────┘ └───────────────┘ └───────────────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
        ▼                 ▼                 ▼
┌───────────────┐ ┌───────────────┐ ┌───────────────┐
│ Model         │ │ Model         │ │ Tool          │
│ Training      │ │ Evaluation    │ │ Creator       │
│ Agent         │ │ Agent         │ │ Agent         │
└───────────────┘ └───────────────┘ └───────────────┘
                          │
                          ▼
                ┌───────────────────┐
                │ Coordinator Agent │
                │ (Oversees all)    │
                └───────────────────┘
```

## Installation

### 1. Install Ollama

Visit [ollama.ai](https://ollama.ai) and install for your platform.

### 2. Pull a Model

```bash
# Recommended models
ollama pull llama3.2        # Good balance of speed and quality
ollama pull qwen2           # Alternative option
ollama pull codellama       # Good for code-heavy tasks
```

### 3. Start Ollama Server

```bash
ollama serve
```

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Run Full Pipeline

```bash
# Basic run
python run_agents.py

# With specific options
python run_agents.py --gender men --model-type xgboost --target-accuracy 0.72

# Test without Ollama (mock mode)
python run_agents.py --mock
```

### Interactive Mode

```bash
python run_agents.py --interactive
```

Commands in interactive mode (with new research/improvement capabilities):
- `status` - Show pipeline status
- `agents` - List available agents
- `tools` - List available tools
- `chat <agent> <message>` - Chat directly with an agent
- `run <stage>` - Run a specific stage
- `research` - Run ResearchAgent to analyze gaps and identify improvements
- `improve [area]` - Full improvement cycle: research -> create tools -> test
  - `improve features` - Focus on feature engineering gaps
  - `improve models` - Focus on model/hyperparameter improvements
  - `improve data` - Focus on data utilization
- `suggest` - Quick suggestions without creating tools
- `checkpoints` - List saved checkpoints
- `resume <id>` - Resume from a checkpoint
- `full` - Run the complete pipeline

### Resume from Checkpoint

```bash
# List available checkpoints
python run_agents.py --list-checkpoints

# Resume from a specific checkpoint
python run_agents.py --resume data_ingestion_20240115_143022_123456
```

### Python API

```python
from agents import Orchestrator, PipelineConfig

# Create configuration
config = PipelineConfig(
    gender="men",
    start_year=2003,
    end_year=2024,
    model_type="xgboost",
    target_accuracy=0.70,
    ollama_model="llama3.2"
)

# Run pipeline
orchestrator = Orchestrator(config)
result = orchestrator.run()

print(f"Best accuracy: {result['best_accuracy']:.4f}")
```

## Checkpointing

The system automatically saves checkpoints at each stage, allowing you to:

- **Resume after failures** - If the process crashes, resume from the last checkpoint
- **Iterate improvements** - Continue training from a previous state
- **Debug issues** - Inspect intermediate states

Checkpoints are saved in the `checkpoints/` directory.

## Tool System

Existing March Madness functions have been wrapped as tools that agents can use:

### Data Loading Tools
- `load_data` - Load NCAA basketball data
- `get_csv_files_list` - List available data files
- `read_csv_file` - Read specific CSV files
- `get_data_summary` - Get comprehensive data summary

### Data Cleaning Tools
- `check_data_quality` - Check for data quality issues
- `get_team_info` - Get team information
- `clean_data_for_training` - Prepare data for training

### Feature Engineering Tools
- `get_season_features` - Get team feature vectors
- `compare_teams` - Compare two teams
- `create_training_data` - Generate training matrices
- `perform_feature_selection` - Select important features

### Model Training Tools
- `train_model` - Train classification models
- `load_trained_model` - Load saved models

### Prediction Tools
- `predict_game` - Predict game outcomes

### Evaluation Tools
- `evaluate_model_performance` - Cross-validation metrics
- `backtest_tournament` - Historical backtesting

## Creating New Tools

The Tool Creator agent can dynamically create new tools:

```python
# In interactive mode
> chat tool_creator Create a tool that calculates upset probability based on seed difference

# The agent will generate Python code for the new tool and register it
```

## Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `gender` | "men" | Tournament type ("men" or "women") |
| `start_year` | 2003 | First year of training data |
| `end_year` | 2024 | Last year of training data |
| `model_type` | "xgboost" | Model type (xgboost, logistic, ensemble) |
| `metric` | "accuracy" | Optimization metric |
| `max_iterations` | 3 | Max improvement iterations |
| `target_accuracy` | 0.70 | Target accuracy to achieve |
| `ollama_model` | "llama3.2" | Ollama model to use |
| `checkpoint_enabled` | True | Enable checkpointing |

## Recommended Ollama Models

| Model | Pros | Cons |
|-------|------|------|
| llama3.2 | Good general performance, fast | May struggle with complex reasoning |
| llama3.1 | Better reasoning | Slower, more memory |
| qwen2 | Good at code and analysis | May need tuning |
| codellama | Excellent for code tasks | Less general knowledge |
| mistral | Fast and capable | Smaller context window |

## Troubleshooting

### Ollama Connection Issues

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start Ollama if needed
ollama serve
```

### Memory Issues

- Use smaller models (e.g., llama3.2 instead of llama3.1:70b)
- Reduce `max_iterations`
- Run in mock mode for testing: `--mock`

### Checkpoint Recovery

```bash
# Find the last successful checkpoint
python run_agents.py --list-checkpoints

# Resume from that checkpoint
python run_agents.py --resume <checkpoint_id>
```

## File Structure

```
agents/
├── __init__.py           # Package exports
├── base.py               # Base Agent and Tool classes
├── checkpoint.py         # Checkpointing system
├── ollama_client.py      # Ollama LLM client
├── orchestrator.py       # Pipeline orchestrator
├── specialized_agents.py # Specialized agent implementations
├── tools.py              # Tool definitions wrapping existing functions
└── README.md            # This file

run_agents.py             # Main entry point
checkpoints/              # Saved checkpoints
```

## Contributing

To add new tools:

1. Add the function to `tools.py`
2. Register it with the tool registry
3. Update agent allowed_tools if needed

To add new agents:

1. Create a new class in `specialized_agents.py`
2. Define allowed_tools and system_prompt
3. Register with the orchestrator
