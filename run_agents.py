#!/usr/bin/env python3
"""
March Madness Multi-Agent Prediction System

Run the full ML pipeline with a team of AI agents.

Usage:
    python run_agents.py                      # Run with defaults
    python run_agents.py --mock               # Test without Ollama
    python run_agents.py --model qwen2        # Use a different model
    python run_agents.py --resume <checkpoint_id>  # Resume from checkpoint
    python run_agents.py --interactive        # Interactive mode
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from agents.orchestrator import Orchestrator, PipelineConfig, run_pipeline
from agents.checkpoint import CheckpointManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('pipeline.log')
    ]
)
logger = logging.getLogger(__name__)


def interactive_mode(orchestrator: Orchestrator):
    """Run in interactive mode for debugging and exploration."""
    print("\n" + "=" * 60)
    print("March Madness Multi-Agent System - Interactive Mode")
    print("=" * 60)
    print("\nCommands:")
    print("  status       - Show pipeline status")
    print("  agents       - List available agents")
    print("  tools        - List available tools")
    print("  chat <agent> <message> - Chat with an agent")
    print("  run <stage>  - Run a specific stage")
    print("  research     - Run research to identify improvements")
    print("  improve [area] - Research and create tools (area: features/models/data)")
    print("  suggest      - Quick suggestions without creating tools")
    print("  plot         - Plot metrics history (saves to plots/ folder)")
    print("  report       - Generate progress report with recommendations")
    print("  convergence  - Check if model has converged")
    print("  checkpoints  - List checkpoints")
    print("  resume <id>  - Resume from checkpoint")
    print("  full         - Run full pipeline")
    print("  help         - Show this help")
    print("  quit         - Exit")
    print()

    while True:
        try:
            user_input = input("\n> ").strip()
            if not user_input:
                continue

            parts = user_input.split(maxsplit=2)
            cmd = parts[0].lower()

            if cmd == "quit" or cmd == "exit":
                print("Goodbye!")
                break

            elif cmd == "help":
                print("\nCommands:")
                print("  status       - Show pipeline status")
                print("  agents       - List available agents")
                print("  tools        - List available tools")
                print("  chat <agent> <message> - Chat with an agent")
                print("  run <stage>  - Run a specific stage")
                print("  research     - Run research to identify improvements")
                print("  improve [area] - Research and create tools (area: features/models/data)")
                print("  suggest      - Quick suggestions without creating tools")
                print("  plot         - Plot metrics history (saves to plots/ folder)")
                print("  report       - Generate progress report with recommendations")
                print("  convergence  - Check if model has converged")
                print("  checkpoints  - List checkpoints")
                print("  resume <id>  - Resume from checkpoint")
                print("  full         - Run full pipeline")
                print("  quit         - Exit")

            elif cmd == "status":
                status = orchestrator.get_status()
                print("\nPipeline Status:")
                for key, value in status.items():
                    print(f"  {key}: {value}")

            elif cmd == "agents":
                print("\nAvailable Agents:")
                for name, agent in orchestrator.agents.items():
                    print(f"  {name}: {agent.get_specialty()}")

            elif cmd == "tools":
                print("\nAvailable Tools:")
                for category in orchestrator.tool_registry.list_categories():
                    print(f"\n  {category}:")
                    for tool in orchestrator.tool_registry.get_by_category(category):
                        print(f"    - {tool.name}: {tool.description[:60]}...")

            elif cmd == "chat":
                if len(parts) < 3:
                    print("Usage: chat <agent_name> <message>")
                    continue
                agent_name = parts[1]
                message = parts[2]
                print(f"\nChatting with {agent_name}...")
                response = orchestrator.chat_with_agent(agent_name, message)
                print(f"\nResponse:\n{response}")

            elif cmd == "run":
                if len(parts) < 2:
                    print("Usage: run <stage_name>")
                    print("Stages: data_ingestion, data_cleaning, feature_engineering,")
                    print("        model_training, model_evaluation, research, tool_creator")
                    continue
                stage_name = parts[1]
                custom_task = parts[2] if len(parts) > 2 else None
                print(f"\nRunning stage: {stage_name}...")
                result = orchestrator.run_single_stage(stage_name, custom_task)
                print(f"\nResult:")
                for key, value in result.items():
                    if key == "result":
                        print(f"  {key}: {str(value)[:500]}...")
                    else:
                        print(f"  {key}: {value}")

            elif cmd == "research":
                print("\nRunning research analysis...")
                print("This will analyze current features, models, and data to identify gaps.\n")
                result = orchestrator.run_single_stage("research",
                    "Analyze the current prediction system comprehensively. "
                    "Use analyze_feature_coverage, suggest_new_features, and list_available_models. "
                    "Provide a prioritized list of improvements to try.")
                if result.get("status") == "success":
                    print(f"\nResearch Findings:\n{result.get('result', 'No results')}")
                else:
                    print(f"\nResearch failed: {result.get('error', 'Unknown error')}")

            elif cmd == "improve":
                focus_area = parts[1] if len(parts) > 1 else None
                if focus_area and focus_area not in ['features', 'models', 'data']:
                    print("Usage: improve [features|models|data]")
                    print("  features - Focus on feature engineering")
                    print("  models   - Focus on model improvements")
                    print("  data     - Focus on data utilization")
                    print("  (no arg) - Analyze all areas")
                    continue
                print(f"\nRunning improvement cycle{f' focused on {focus_area}' if focus_area else ''}...")
                print("This will: 1) Research gaps, 2) Create tools, 3) Run experiments\n")
                result = orchestrator.research_and_improve(focus_area)
                print("\n" + "=" * 40)
                print("IMPROVEMENT CYCLE RESULTS")
                print("=" * 40)
                if result.get("research"):
                    print(f"\nResearch: {result['research'].get('status', 'unknown')}")
                if result.get("tools_created"):
                    print(f"Tools created: {result['tools_created'].get('status', 'unknown')}")
                if result.get("experiments"):
                    print(f"\nExperiment results:\n{str(result['experiments'])[:500]}...")

            elif cmd == "suggest":
                print("\nGenerating quick improvement suggestions...")
                result = orchestrator.suggest_improvements()
                print(f"\nSuggestions:\n{result}")

            elif cmd == "checkpoints":
                checkpoints = orchestrator.list_checkpoints()
                if not checkpoints:
                    print("\nNo checkpoints found.")
                else:
                    print("\nCheckpoints:")
                    for cp in checkpoints:
                        print(f"  {cp['checkpoint_id']}: {cp['stage']} - {cp['description']}")

            elif cmd == "resume":
                if len(parts) < 2:
                    print("Usage: resume <checkpoint_id>")
                    continue
                checkpoint_id = parts[1]
                print(f"\nResuming from checkpoint: {checkpoint_id}...")
                result = orchestrator.run(resume_from_checkpoint=checkpoint_id)
                print(f"\nPipeline result: {'Success' if result['success'] else 'Failed'}")
                print(f"Best accuracy: {result['best_accuracy']:.4f}")

            elif cmd == "plot":
                print("\nGenerating metrics plot...")
                result = orchestrator.plot_progress()
                if result.get("error"):
                    print(f"Error: {result['error']}")
                else:
                    print(f"Plot saved to: {result.get('plot_saved_to')}")
                    print(f"Metrics plotted: {result.get('metrics_plotted')}")
                    print(f"Iterations included: {result.get('iterations')}")

            elif cmd == "report":
                print("\nGenerating progress report...")
                report = orchestrator.get_progress_report()
                if report.get("status") == "empty":
                    print("No metrics recorded yet. Run the pipeline first.")
                else:
                    print("\n" + "=" * 50)
                    print("PROGRESS REPORT")
                    print("=" * 50)
                    print(f"\nTotal iterations: {report.get('total_iterations', 0)}")

                    summary = report.get('metrics_summary', {})
                    if summary.get('accuracy'):
                        acc = summary['accuracy']
                        print(f"\nAccuracy:")
                        print(f"  Current: {acc.get('current', 'N/A'):.4f}" if acc.get('current') else "  Current: N/A")
                        print(f"  Best:    {acc.get('best', 'N/A'):.4f}" if acc.get('best') else "  Best: N/A")
                        print(f"  Average: {acc.get('average', 'N/A'):.4f}" if acc.get('average') else "  Average: N/A")
                        print(f"  Improvement: {acc.get('improvement', 0):.4f}")

                    trend = report.get('trend_analysis', {})
                    print(f"\nTrend: {trend.get('trend', 'unknown')}")
                    print(f"Converged: {trend.get('is_converged', False)}")

                    print("\nRecommendations:")
                    for rec in report.get('recommendations', []):
                        print(f"  - {rec}")

            elif cmd == "convergence":
                print("\nChecking convergence status...")
                result = orchestrator.get_convergence_status()
                print(f"\nConverged: {result.get('converged', False)}")
                print(f"Recent best: {result.get('recent_best', 'N/A')}")
                print(f"Overall best: {result.get('overall_best', 'N/A')}")
                print(f"Is plateau: {result.get('is_plateau', False)}")
                print(f"\nRecommendation: {result.get('recommendation', 'N/A')}")

            elif cmd == "full":
                print("\nRunning full pipeline...")
                result = orchestrator.run()
                print(f"\nPipeline result: {'Success' if result['success'] else 'Failed'}")
                print(f"Best accuracy: {result['best_accuracy']:.4f}")
                print(f"Iterations: {result['iterations']}")
                if result.get('metrics_plot'):
                    print(f"Metrics plot: {result['metrics_plot']}")
                if result.get('metrics_report'):
                    print(f"Full report: {result['metrics_report']}")

            else:
                print(f"Unknown command: {cmd}. Type 'help' for available commands.")

        except KeyboardInterrupt:
            print("\nInterrupted. Type 'quit' to exit.")
        except Exception as e:
            print(f"Error: {e}")
            logger.exception("Error in interactive mode")


def main():
    parser = argparse.ArgumentParser(
        description="March Madness Multi-Agent Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_agents.py                    # Run with defaults
  python run_agents.py --mock             # Test without Ollama
  python run_agents.py --model qwen2      # Use qwen2 model
  python run_agents.py --interactive      # Interactive mode
  python run_agents.py --resume abc123    # Resume from checkpoint

Available Ollama Models (common choices):
  - llama3.2 (default)
  - llama3.1
  - qwen2
  - mistral
  - codellama
  - phi3

To install Ollama:
  1. Visit https://ollama.ai
  2. Install for your platform
  3. Run: ollama pull llama3.2
  4. Start server: ollama serve
"""
    )

    parser.add_argument(
        "--gender", "-g",
        choices=["men", "women"],
        default="men",
        help="Tournament gender (default: men)"
    )

    parser.add_argument(
        "--start-year",
        type=int,
        default=2003,
        help="First year of training data (default: 2003)"
    )

    parser.add_argument(
        "--end-year",
        type=int,
        default=2024,
        help="Last year of training data (default: 2024)"
    )

    parser.add_argument(
        "--model-type",
        choices=["xgboost", "logistic", "ensemble"],
        default="xgboost",
        help="ML model type (default: xgboost)"
    )

    parser.add_argument(
        "--target-accuracy",
        type=float,
        default=0.70,
        help="Target accuracy to achieve (default: 0.70)"
    )

    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum improvement iterations (default: 3)"
    )

    parser.add_argument(
        "--ollama-model",
        default="llama3.2",
        help="Ollama model to use (default: llama3.2)"
    )

    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama server URL (default: http://localhost:11434)"
    )

    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock LLM for testing (no Ollama needed)"
    )

    parser.add_argument(
        "--resume",
        type=str,
        help="Checkpoint ID to resume from"
    )

    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )

    parser.add_argument(
        "--list-checkpoints",
        action="store_true",
        help="List all available checkpoints and exit"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # List checkpoints and exit
    if args.list_checkpoints:
        cm = CheckpointManager()
        runs = cm.list_runs()
        if not runs:
            print("No runs found.")
        else:
            for run in runs:
                print(f"\nRun: {run['run_id']}")
                print(f"  Created: {run['created']}")
                print(f"  Checkpoints: {run['checkpoint_count']}")
                print(f"  Latest stage: {run['latest_stage']}")

                # List checkpoints for this run
                checkpoints = cm.list_checkpoints(run['run_id'])
                for cp in checkpoints:
                    print(f"    - {cp['checkpoint_id']}: {cp['stage']}")
        return

    # Create config
    config = PipelineConfig(
        gender=args.gender,
        start_year=args.start_year,
        end_year=args.end_year,
        model_type=args.model_type,
        target_accuracy=args.target_accuracy,
        max_iterations=args.max_iterations,
        ollama_model=args.ollama_model,
        ollama_base_url=args.ollama_url,
        use_mock_llm=args.mock
    )

    # Create orchestrator
    print("\n" + "=" * 60)
    print("March Madness Multi-Agent Prediction System")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"  Gender: {config.gender}")
    print(f"  Years: {config.start_year}-{config.end_year}")
    print(f"  Model: {config.model_type}")
    print(f"  Target accuracy: {config.target_accuracy}")
    print(f"  Ollama model: {config.ollama_model}")
    print(f"  Mock mode: {config.use_mock_llm}")
    print()

    orchestrator = Orchestrator(config)

    if args.interactive:
        interactive_mode(orchestrator)
    else:
        # Run the pipeline
        result = orchestrator.run(resume_from_checkpoint=args.resume)

        # Print summary
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        print(f"Success: {result['success']}")
        print(f"Best accuracy: {result['best_accuracy']:.4f}")
        print(f"Iterations: {result['iterations']}")
        if result['duration_seconds']:
            print(f"Duration: {result['duration_seconds']:.1f}s")
        if result['errors']:
            print(f"Errors: {len(result['errors'])}")
            for err in result['errors']:
                print(f"  - {err}")

        return 0 if result['success'] else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
