"""
Orchestrator for the multi-agent March Madness prediction pipeline.

Manages the full workflow from data ingestion to model evaluation,
with checkpointing for fault tolerance.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Callable

from .base import Agent, ToolRegistry
from .checkpoint import CheckpointManager, CheckpointContext
from .ollama_client import OllamaClient, OllamaConfig, create_client
from .tools import create_tool_registry, record_metrics, check_convergence, get_metrics_tracker, reset_metrics_tracker
from .specialized_agents import create_agent_team

logger = logging.getLogger(__name__)


class PipelineStage(Enum):
    """Stages in the ML pipeline."""
    INIT = "initialization"
    DATA_INGESTION = "data_ingestion"
    DATA_CLEANING = "data_cleaning"
    FEATURE_ENGINEERING = "feature_engineering"
    MODEL_TRAINING = "model_training"
    MODEL_EVALUATION = "model_evaluation"
    ITERATION = "iteration"
    COMPLETE = "complete"


@dataclass
class PipelineConfig:
    """Configuration for the pipeline."""
    gender: str = "men"
    start_year: int = 2003
    end_year: int = 2024
    model_type: str = "xgboost"
    metric: str = "accuracy"
    max_iterations: int = 3
    target_accuracy: float = 0.70
    checkpoint_enabled: bool = True
    checkpoint_dir: str = "checkpoints"
    ollama_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"
    use_mock_llm: bool = False  # For testing without Ollama
    # Convergence settings
    convergence_patience: int = 3  # Stop if no improvement in last N iterations
    min_improvement: float = 0.005  # Minimum improvement to continue (0.5%)
    auto_stop_on_convergence: bool = True  # Automatically stop when converged


@dataclass
class PipelineState:
    """Current state of the pipeline."""
    stage: PipelineStage = PipelineStage.INIT
    iteration: int = 0
    best_accuracy: float = 0.0
    last_evaluation: Optional[Dict] = None
    errors: List[str] = field(default_factory=list)
    history: List[Dict] = field(default_factory=list)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    def to_dict(self) -> Dict:
        return {
            "stage": self.stage.value,
            "iteration": self.iteration,
            "best_accuracy": self.best_accuracy,
            "last_evaluation": self.last_evaluation,
            "errors": self.errors,
            "history": self.history,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'PipelineState':
        state = cls()
        state.stage = PipelineStage(data.get("stage", "initialization"))
        state.iteration = data.get("iteration", 0)
        state.best_accuracy = data.get("best_accuracy", 0.0)
        state.last_evaluation = data.get("last_evaluation")
        state.errors = data.get("errors", [])
        state.history = data.get("history", [])
        if data.get("start_time"):
            state.start_time = datetime.fromisoformat(data["start_time"])
        if data.get("end_time"):
            state.end_time = datetime.fromisoformat(data["end_time"])
        return state


class Orchestrator:
    """
    Manages the multi-agent ML pipeline.

    Coordinates specialized agents through the full workflow:
    1. Data Ingestion
    2. Data Cleaning
    3. Feature Engineering
    4. Model Training
    5. Model Evaluation
    6. Iteration (if needed)

    Features:
    - Automatic checkpointing at each stage
    - Resume from checkpoint on failure
    - Iterative improvement loop
    - Progress tracking and logging
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.state = PipelineState()
        self.checkpoint_manager = None
        self.llm_client = None
        self.tool_registry = None
        self.agents = None

        # Initialize components
        self._initialize()

    def _initialize(self):
        """Initialize all components."""
        logger.info("Initializing orchestrator...")

        # Reset metrics tracker for new run
        reset_metrics_tracker()

        # Create checkpoint manager
        if self.config.checkpoint_enabled:
            self.checkpoint_manager = CheckpointManager(
                checkpoint_dir=self.config.checkpoint_dir,
                max_checkpoints=10
            )
            logger.info(f"Checkpoint manager initialized: {self.checkpoint_manager.current_run_id}")

        # Create LLM client
        ollama_config = OllamaConfig(
            base_url=self.config.ollama_base_url,
            model=self.config.ollama_model
        )
        self.llm_client = create_client(
            use_mock=self.config.use_mock_llm,
            **ollama_config.__dict__
        )
        logger.info(f"LLM client initialized: {type(self.llm_client).__name__}")

        # Create tool registry
        self.tool_registry = create_tool_registry()
        logger.info(f"Tool registry initialized with {len(self.tool_registry.list_tools())} tools")

        # Create agent team
        self.agents = create_agent_team(self.llm_client, self.tool_registry)
        logger.info(f"Agent team initialized with {len(self.agents)} agents")

    def _save_checkpoint(self, stage: str, description: str, artifacts: Optional[Dict] = None):
        """Save a checkpoint for the current state."""
        if not self.checkpoint_manager:
            return

        agent_states = {
            name: agent.get_state()
            for name, agent in self.agents.items()
        }

        self.checkpoint_manager.save_checkpoint(
            stage=stage,
            description=description,
            agent_states=agent_states,
            pipeline_state=self.state.to_dict(),
            data_artifacts=artifacts
        )

    def _load_checkpoint(self, checkpoint_id: Optional[str] = None) -> bool:
        """Load state from a checkpoint."""
        if not self.checkpoint_manager:
            return False

        checkpoint = self.checkpoint_manager.load_checkpoint(checkpoint_id)
        if not checkpoint:
            return False

        # Restore pipeline state
        if "pipeline_state" in checkpoint:
            self.state = PipelineState.from_dict(checkpoint["pipeline_state"])

        # Restore agent states
        if "agent_states" in checkpoint:
            for name, state in checkpoint["agent_states"].items():
                if name in self.agents:
                    self.agents[name].restore_state(state)

        logger.info(f"Restored from checkpoint: {checkpoint.get('checkpoint_id')}")
        return True

    def _run_stage(
        self,
        stage: PipelineStage,
        agent_name: str,
        task: str,
        artifacts_callback: Optional[Callable] = None
    ) -> Dict[str, Any]:
        """Run a single pipeline stage."""
        logger.info(f"Starting stage: {stage.value}")
        self.state.stage = stage

        agent = self.agents.get(agent_name)
        if not agent:
            raise ValueError(f"Unknown agent: {agent_name}")

        start_time = time.time()

        try:
            result = agent.run(task)
            elapsed = time.time() - start_time

            stage_result = {
                "stage": stage.value,
                "agent": agent_name,
                "result": result,
                "elapsed_time": elapsed,
                "status": "success"
            }

            self.state.history.append(stage_result)

            # Save checkpoint
            artifacts = artifacts_callback() if artifacts_callback else None
            self._save_checkpoint(
                stage=stage.value,
                description=f"Completed {stage.value}",
                artifacts=artifacts
            )

            return stage_result

        except Exception as e:
            elapsed = time.time() - start_time
            error_msg = f"Error in {stage.value}: {str(e)}"
            logger.error(error_msg)
            self.state.errors.append(error_msg)

            stage_result = {
                "stage": stage.value,
                "agent": agent_name,
                "error": str(e),
                "elapsed_time": elapsed,
                "status": "failed"
            }

            self.state.history.append(stage_result)

            # Save error checkpoint
            self._save_checkpoint(
                stage=f"{stage.value}_error",
                description=f"Error in {stage.value}: {str(e)}"
            )

            return stage_result

    def run(self, resume_from_checkpoint: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the full ML pipeline.

        Args:
            resume_from_checkpoint: Optional checkpoint ID to resume from

        Returns:
            Dictionary with pipeline results
        """
        self.state.start_time = datetime.now()
        logger.info("=" * 60)
        logger.info("Starting March Madness ML Pipeline")
        logger.info("=" * 60)

        # Try to resume from checkpoint
        if resume_from_checkpoint:
            if self._load_checkpoint(resume_from_checkpoint):
                logger.info(f"Resuming from stage: {self.state.stage.value}")
            else:
                logger.warning("Could not load checkpoint, starting fresh")

        try:
            # Stage 1: Data Ingestion
            if self.state.stage.value <= PipelineStage.DATA_INGESTION.value:
                result = self._run_stage(
                    PipelineStage.DATA_INGESTION,
                    "data_ingestion",
                    f"Load all NCAA basketball data for {self.config.gender}'s tournaments. "
                    f"Explore the available data files and provide a comprehensive summary."
                )
                if result["status"] == "failed":
                    return self._finalize(success=False)

            # Stage 2: Data Cleaning
            if self.state.stage.value <= PipelineStage.DATA_CLEANING.value:
                result = self._run_stage(
                    PipelineStage.DATA_CLEANING,
                    "data_cleaning",
                    f"Check data quality for all datasets. Identify any issues with missing values, "
                    f"outliers, or inconsistencies. Prepare the data for training using years "
                    f"{self.config.start_year} to {self.config.end_year}."
                )
                if result["status"] == "failed":
                    return self._finalize(success=False)

            # Stage 3: Feature Engineering
            if self.state.stage.value <= PipelineStage.FEATURE_ENGINEERING.value:
                result = self._run_stage(
                    PipelineStage.FEATURE_ENGINEERING,
                    "feature_engineering",
                    f"Create training data from years {self.config.start_year} to {self.config.end_year}. "
                    f"Perform feature selection to identify the most important predictors."
                )
                if result["status"] == "failed":
                    return self._finalize(success=False)

            # Iteration loop
            while self.state.iteration < self.config.max_iterations:
                self.state.iteration += 1
                logger.info(f"--- Iteration {self.state.iteration}/{self.config.max_iterations} ---")

                # Stage 4: Model Training
                result = self._run_stage(
                    PipelineStage.MODEL_TRAINING,
                    "model_training",
                    f"Train a {self.config.model_type} model optimizing for {self.config.metric}. "
                    f"Make sure training data is loaded first."
                )
                if result["status"] == "failed":
                    continue  # Try again in next iteration

                # Stage 5: Model Evaluation
                result = self._run_stage(
                    PipelineStage.MODEL_EVALUATION,
                    "model_evaluation",
                    f"Evaluate the trained model. Run cross-validation and backtest on "
                    f"recent tournament years. Report accuracy, precision, recall, and F1 scores."
                )

                # Extract accuracy from result and record metrics
                if result["status"] == "success":
                    self.state.last_evaluation = result
                    # Try to parse metrics from the result
                    result_text = str(result.get("result", ""))
                    import re

                    # Extract various metrics
                    metrics_found = {}
                    for metric_name in ["accuracy", "precision", "recall", "f1"]:
                        match = re.search(rf'{metric_name}[:\s]+(\d+\.?\d*)', result_text.lower())
                        if match:
                            value = float(match.group(1))
                            if value > 1:  # It's a percentage
                                value = value / 100
                            metrics_found[metric_name] = value

                    accuracy = metrics_found.get("accuracy", 0)

                    if accuracy > 0:
                        # Record metrics for visualization
                        record_metrics(
                            iteration=self.state.iteration,
                            accuracy=accuracy,
                            precision=metrics_found.get("precision"),
                            recall=metrics_found.get("recall"),
                            f1=metrics_found.get("f1"),
                            model_type=self.config.model_type,
                            notes=f"Iteration {self.state.iteration}"
                        )

                        if accuracy > self.state.best_accuracy:
                            self.state.best_accuracy = accuracy
                            logger.info(f"New best accuracy: {accuracy:.4f}")

                # Check if we've reached target
                if self.state.best_accuracy >= self.config.target_accuracy:
                    logger.info(f"Target accuracy reached: {self.state.best_accuracy:.4f}")
                    break

                # Check for convergence (no significant improvement)
                if self.config.auto_stop_on_convergence and self.state.iteration >= self.config.convergence_patience:
                    convergence_result = check_convergence(
                        patience=self.config.convergence_patience,
                        min_improvement=self.config.min_improvement
                    )
                    if convergence_result.get("converged"):
                        logger.info(f"Model converged - {convergence_result.get('recommendation')}")
                        logger.info(f"Best accuracy achieved: {self.state.best_accuracy:.4f}")
                        break

                # If not last iteration, run research and improvement cycle
                if self.state.iteration < self.config.max_iterations:
                    # Step 1: Research - identify gaps and improvement opportunities
                    logger.info("Researching potential improvements...")
                    research_result = self._run_stage(
                        PipelineStage.ITERATION,
                        "research",
                        f"The current model accuracy is {self.state.best_accuracy:.4f}, "
                        f"below target of {self.config.target_accuracy:.4f}. "
                        f"Analyze what features are being used, what's missing, and what models "
                        f"haven't been tried. Use analyze_feature_coverage, suggest_new_features, "
                        f"and list_available_models to identify gaps. "
                        f"Provide a prioritized list of specific improvements to try."
                    )

                    # Step 2: Tool Creation - create any needed tools
                    if research_result.get("status") == "success":
                        research_findings = research_result.get("result", "")
                        logger.info("Creating tools for identified improvements...")
                        self._run_stage(
                            PipelineStage.ITERATION,
                            "tool_creator",
                            f"Based on research findings:\n{research_findings}\n\n"
                            f"Create any new tools needed to implement the top improvements. "
                            f"Focus on: 1) New feature engineering functions, 2) Alternative model configurations, "
                            f"3) Data processing utilities. Use read_source_file to understand existing patterns "
                            f"before creating new tools. Test each tool after creation."
                        )

                    # Step 3: Coordinator decides next action
                    logger.info("Coordinating next iteration...")
                    self._run_stage(
                        PipelineStage.ITERATION,
                        "coordinator",
                        f"Current accuracy: {self.state.best_accuracy:.4f}, target: {self.config.target_accuracy:.4f}. "
                        f"Research has been done and new tools may have been created. "
                        f"Decide what specific action to take next: try new features, different model, "
                        f"or different hyperparameters. Delegate to the appropriate agent."
                    )

            self.state.stage = PipelineStage.COMPLETE
            return self._finalize(success=True)

        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            self.state.errors.append(str(e))
            return self._finalize(success=False)

    def _finalize(self, success: bool) -> Dict[str, Any]:
        """Finalize the pipeline and return results."""
        self.state.end_time = datetime.now()

        duration = None
        if self.state.start_time and self.state.end_time:
            duration = (self.state.end_time - self.state.start_time).total_seconds()

        # Generate final metrics visualization and report
        from .tools import plot_metrics_history, save_metrics_report, get_metrics_tracker
        plot_result = None
        report_result = None

        tracker = get_metrics_tracker()
        if tracker.get_history():
            try:
                plot_result = plot_metrics_history(
                    metrics=["accuracy", "f1"],
                    show_annotations=True
                )
                logger.info(f"Metrics plot saved to: {plot_result.get('plot_saved_to')}")
            except Exception as e:
                logger.warning(f"Could not generate plot: {e}")

            try:
                report_result = save_metrics_report()
                logger.info(f"Metrics report saved to: {report_result.get('report_saved_to')}")
            except Exception as e:
                logger.warning(f"Could not save report: {e}")

        result = {
            "success": success,
            "final_stage": self.state.stage.value,
            "iterations": self.state.iteration,
            "best_accuracy": self.state.best_accuracy,
            "duration_seconds": duration,
            "errors": self.state.errors,
            "history": self.state.history,
            "metrics_plot": plot_result.get("plot_saved_to") if plot_result else None,
            "metrics_report": report_result.get("report_saved_to") if report_result else None
        }

        # Save final checkpoint
        self._save_checkpoint(
            stage="final",
            description=f"Pipeline {'completed' if success else 'failed'}",
            artifacts={"final_result": result}
        )

        logger.info("=" * 60)
        logger.info(f"Pipeline {'completed' if success else 'failed'}")
        logger.info(f"Best accuracy: {self.state.best_accuracy:.4f}")
        logger.info(f"Iterations: {self.state.iteration}")
        if duration:
            logger.info(f"Duration: {duration:.1f}s")
        if result.get("metrics_plot"):
            logger.info(f"View progress plot: {result['metrics_plot']}")
        logger.info("=" * 60)

        return result

    def run_single_stage(self, stage_name: str, custom_task: Optional[str] = None) -> Dict[str, Any]:
        """
        Run a single stage of the pipeline (useful for debugging).

        Args:
            stage_name: Name of the stage to run
            custom_task: Optional custom task description

        Returns:
            Stage result dictionary
        """
        stage_map = {
            "data_ingestion": (PipelineStage.DATA_INGESTION, "data_ingestion"),
            "data_cleaning": (PipelineStage.DATA_CLEANING, "data_cleaning"),
            "feature_engineering": (PipelineStage.FEATURE_ENGINEERING, "feature_engineering"),
            "model_training": (PipelineStage.MODEL_TRAINING, "model_training"),
            "model_evaluation": (PipelineStage.MODEL_EVALUATION, "model_evaluation"),
            "research": (PipelineStage.ITERATION, "research"),
            "tool_creator": (PipelineStage.ITERATION, "tool_creator"),
            "coordinator": (PipelineStage.ITERATION, "coordinator"),
        }

        if stage_name not in stage_map:
            return {"error": f"Unknown stage: {stage_name}. Available: {list(stage_map.keys())}"}

        stage, agent_name = stage_map[stage_name]
        task = custom_task or f"Execute the {stage_name} stage of the pipeline."

        return self._run_stage(stage, agent_name, task)

    def chat_with_agent(self, agent_name: str, message: str) -> str:
        """
        Have a direct conversation with a specific agent.

        Args:
            agent_name: Name of the agent to chat with
            message: Message to send

        Returns:
            Agent's response
        """
        if agent_name not in self.agents:
            return f"Unknown agent: {agent_name}. Available: {list(self.agents.keys())}"

        return self.agents[agent_name].run(message)

    def get_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        return {
            "current_stage": self.state.stage.value,
            "iteration": self.state.iteration,
            "best_accuracy": self.state.best_accuracy,
            "error_count": len(self.state.errors),
            "agents": list(self.agents.keys()),
            "tools": self.tool_registry.list_tools(),
            "checkpoint_run_id": self.checkpoint_manager.current_run_id if self.checkpoint_manager else None
        }

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all available checkpoints."""
        if not self.checkpoint_manager:
            return []
        return self.checkpoint_manager.list_checkpoints()

    def research_and_improve(self, focus_area: Optional[str] = None) -> Dict[str, Any]:
        """
        Run a research and improvement cycle to identify and implement enhancements.

        This is useful for exploring improvements without running the full pipeline.

        Args:
            focus_area: Optional specific area to focus on
                       ('features', 'models', 'data', or None for all)

        Returns:
            Dictionary with research findings and any tools created
        """
        results = {"research": None, "tools_created": [], "experiments": None}

        # Customize research prompt based on focus area
        focus_prompts = {
            "features": "Focus specifically on feature engineering improvements. "
                       "What new features could be created from the existing data? "
                       "Use suggest_new_features and analyze_feature_coverage.",
            "models": "Focus specifically on model improvements. "
                     "What models haven't been tried? What hyperparameters could be tuned? "
                     "Use list_available_models to see options.",
            "data": "Focus specifically on data utilization. "
                   "Is all available data being used effectively? "
                   "Check what columns exist in the CSVs vs what's being used."
        }

        focus_text = focus_prompts.get(focus_area,
            "Analyze all aspects: features, models, and data utilization.")

        # Step 1: Research
        logger.info("Running research analysis...")
        research_result = self._run_stage(
            PipelineStage.ITERATION,
            "research",
            f"Analyze the current prediction system and identify improvements. {focus_text} "
            f"Provide specific, actionable recommendations with implementation details."
        )
        results["research"] = research_result

        if research_result.get("status") != "success":
            return results

        # Step 2: Create tools for improvements
        logger.info("Creating tools for identified improvements...")
        tool_result = self._run_stage(
            PipelineStage.ITERATION,
            "tool_creator",
            f"Based on research findings:\n{research_result.get('result', '')}\n\n"
            f"Create tools to implement the top 2-3 improvements. "
            f"For each improvement: 1) Read existing code patterns, 2) Design the tool, "
            f"3) Create and register it, 4) Test it works."
        )
        results["tools_created"] = tool_result

        # Step 3: Run experiments if tools were created
        if tool_result.get("status") == "success":
            logger.info("Running experiments with new tools...")
            exp_result = self.chat_with_agent(
                "model_training",
                "Use the new tools that were just created to run experiments. "
                "Try different configurations and report which works best."
            )
            results["experiments"] = exp_result

        return results

    def suggest_improvements(self) -> Dict[str, Any]:
        """
        Quick analysis of potential improvements without creating tools.

        Returns:
            Dictionary with suggestions from the research agent
        """
        return self.chat_with_agent(
            "research",
            "Analyze the current system and provide a quick summary of: "
            "1) Top 3 feature engineering improvements to try "
            "2) Top 3 model/hyperparameter changes to try "
            "3) Any data that's available but not being used "
            "Be specific and actionable."
        )

    def plot_progress(self, save_path: str = None) -> Dict[str, Any]:
        """
        Plot the metrics history showing model improvement over iterations.

        Args:
            save_path: Optional custom path to save the plot

        Returns:
            Dictionary with plot information
        """
        from .tools import plot_metrics_history
        return plot_metrics_history(
            metrics=["accuracy", "f1"],
            save_path=save_path,
            show_annotations=True
        )

    def get_progress_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive progress report.

        Returns:
            Dictionary with detailed progress analysis and recommendations
        """
        from .tools import generate_progress_report
        return generate_progress_report()

    def get_convergence_status(self) -> Dict[str, Any]:
        """
        Check if the model has converged.

        Returns:
            Dictionary with convergence status and recommendations
        """
        return check_convergence(
            patience=self.config.convergence_patience,
            min_improvement=self.config.min_improvement
        )


def run_pipeline(
    gender: str = "men",
    start_year: int = 2003,
    end_year: int = 2024,
    model_type: str = "xgboost",
    target_accuracy: float = 0.70,
    max_iterations: int = 3,
    ollama_model: str = "llama3.2",
    use_mock: bool = False,
    resume_checkpoint: Optional[str] = None
) -> Dict[str, Any]:
    """
    Convenience function to run the full pipeline.

    Args:
        gender: 'men' or 'women'
        start_year: First year of training data
        end_year: Last year of training data
        model_type: Type of model to train
        target_accuracy: Target accuracy to achieve
        max_iterations: Maximum improvement iterations
        ollama_model: Ollama model to use
        use_mock: Use mock LLM for testing
        resume_checkpoint: Checkpoint ID to resume from

    Returns:
        Pipeline results dictionary
    """
    config = PipelineConfig(
        gender=gender,
        start_year=start_year,
        end_year=end_year,
        model_type=model_type,
        target_accuracy=target_accuracy,
        max_iterations=max_iterations,
        ollama_model=ollama_model,
        use_mock_llm=use_mock
    )

    orchestrator = Orchestrator(config)
    return orchestrator.run(resume_from_checkpoint=resume_checkpoint)
