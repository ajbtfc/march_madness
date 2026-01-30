"""
Checkpoint system for fault-tolerant agent execution.

Provides automatic state persistence and recovery to handle
interruptions, crashes, and long-running operations.
"""

import json
import os
import pickle
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field, asdict
import shutil

logger = logging.getLogger(__name__)


@dataclass
class Checkpoint:
    """Represents a single checkpoint in time."""
    checkpoint_id: str
    timestamp: str
    stage: str
    description: str
    agent_states: Dict[str, Any] = field(default_factory=dict)
    pipeline_state: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> 'Checkpoint':
        return cls(**data)


class CheckpointManager:
    """
    Manages checkpoints for the agent pipeline.

    Features:
    - Automatic periodic checkpointing
    - Stage-based checkpoints
    - Checkpoint restoration
    - Cleanup of old checkpoints
    - Data integrity verification
    """

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        max_checkpoints: int = 10,
        auto_cleanup: bool = True
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.auto_cleanup = auto_cleanup
        self.current_run_id = self._generate_run_id()

        # Create run-specific directory
        self.run_dir = self.checkpoint_dir / self.current_run_id
        self.run_dir.mkdir(exist_ok=True)

        logger.info(f"CheckpointManager initialized. Run ID: {self.current_run_id}")

    def _generate_run_id(self) -> str:
        """Generate a unique run ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        random_suffix = hashlib.md5(str(datetime.now().timestamp()).encode()).hexdigest()[:6]
        return f"run_{timestamp}_{random_suffix}"

    def _generate_checkpoint_id(self, stage: str) -> str:
        """Generate a unique checkpoint ID."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return f"{stage}_{timestamp}"

    def _compute_checksum(self, data: bytes) -> str:
        """Compute SHA256 checksum for data integrity."""
        return hashlib.sha256(data).hexdigest()

    def save_checkpoint(
        self,
        stage: str,
        description: str,
        agent_states: Optional[Dict[str, Any]] = None,
        pipeline_state: Optional[Dict[str, Any]] = None,
        data_artifacts: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Save a checkpoint.

        Args:
            stage: The current stage name (e.g., 'data_ingestion', 'training')
            description: Human-readable description
            agent_states: Dictionary of agent states
            pipeline_state: Overall pipeline state
            data_artifacts: Large data objects to pickle separately
            metadata: Additional metadata

        Returns:
            The checkpoint ID
        """
        checkpoint_id = self._generate_checkpoint_id(stage)

        checkpoint = Checkpoint(
            checkpoint_id=checkpoint_id,
            timestamp=datetime.now().isoformat(),
            stage=stage,
            description=description,
            agent_states=agent_states or {},
            pipeline_state=pipeline_state or {},
            metadata=metadata or {}
        )

        # Create checkpoint directory
        checkpoint_path = self.run_dir / checkpoint_id
        checkpoint_path.mkdir(exist_ok=True)

        # Save main checkpoint metadata as JSON
        metadata_file = checkpoint_path / "checkpoint.json"
        with open(metadata_file, 'w') as f:
            json.dump(checkpoint.to_dict(), f, indent=2, default=str)

        # Save data artifacts as pickle files
        if data_artifacts:
            for name, data in data_artifacts.items():
                artifact_file = checkpoint_path / f"{name}.pkl"
                with open(artifact_file, 'wb') as f:
                    pickle.dump(data, f)

                # Save checksum
                with open(artifact_file, 'rb') as f:
                    checksum = self._compute_checksum(f.read())
                checksum_file = checkpoint_path / f"{name}.checksum"
                with open(checksum_file, 'w') as f:
                    f.write(checksum)

        # Save manifest
        manifest = {
            "checkpoint_id": checkpoint_id,
            "files": list(checkpoint_path.glob("*")),
            "created": datetime.now().isoformat()
        }
        manifest_file = checkpoint_path / "manifest.json"
        with open(manifest_file, 'w') as f:
            json.dump(manifest, f, indent=2, default=str)

        logger.info(f"Checkpoint saved: {checkpoint_id} at stage '{stage}'")

        # Cleanup old checkpoints if needed
        if self.auto_cleanup:
            self._cleanup_old_checkpoints()

        return checkpoint_id

    def load_checkpoint(
        self,
        checkpoint_id: Optional[str] = None,
        run_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Load a checkpoint.

        Args:
            checkpoint_id: Specific checkpoint to load (loads latest if None)
            run_id: Run ID to load from (uses current run if None)

        Returns:
            Dictionary with checkpoint data and artifacts, or None
        """
        run_dir = self.checkpoint_dir / (run_id or self.current_run_id)

        if not run_dir.exists():
            logger.warning(f"Run directory not found: {run_dir}")
            return None

        # Find checkpoint
        if checkpoint_id:
            checkpoint_path = run_dir / checkpoint_id
        else:
            # Get latest checkpoint
            checkpoints = sorted(run_dir.iterdir(), key=lambda x: x.stat().st_mtime)
            if not checkpoints:
                logger.warning("No checkpoints found")
                return None
            checkpoint_path = checkpoints[-1]
            checkpoint_id = checkpoint_path.name

        if not checkpoint_path.exists():
            logger.warning(f"Checkpoint not found: {checkpoint_id}")
            return None

        # Load metadata
        metadata_file = checkpoint_path / "checkpoint.json"
        if not metadata_file.exists():
            logger.warning(f"Checkpoint metadata not found: {metadata_file}")
            return None

        with open(metadata_file, 'r') as f:
            checkpoint_data = json.load(f)

        # Load artifacts
        artifacts = {}
        for pkl_file in checkpoint_path.glob("*.pkl"):
            name = pkl_file.stem

            # Verify checksum
            checksum_file = checkpoint_path / f"{name}.checksum"
            if checksum_file.exists():
                with open(checksum_file, 'r') as f:
                    expected_checksum = f.read().strip()
                with open(pkl_file, 'rb') as f:
                    actual_checksum = self._compute_checksum(f.read())
                if expected_checksum != actual_checksum:
                    logger.error(f"Checksum mismatch for {name}. Data may be corrupted.")
                    continue

            # Load artifact
            with open(pkl_file, 'rb') as f:
                artifacts[name] = pickle.load(f)

        checkpoint_data["artifacts"] = artifacts
        logger.info(f"Loaded checkpoint: {checkpoint_id}")

        return checkpoint_data

    def list_checkpoints(self, run_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List all checkpoints for a run.

        Args:
            run_id: Run ID to list checkpoints for (uses current if None)

        Returns:
            List of checkpoint summaries
        """
        run_dir = self.checkpoint_dir / (run_id or self.current_run_id)

        if not run_dir.exists():
            return []

        checkpoints = []
        for checkpoint_path in sorted(run_dir.iterdir()):
            if not checkpoint_path.is_dir():
                continue

            metadata_file = checkpoint_path / "checkpoint.json"
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    data = json.load(f)
                    checkpoints.append({
                        "checkpoint_id": data.get("checkpoint_id"),
                        "timestamp": data.get("timestamp"),
                        "stage": data.get("stage"),
                        "description": data.get("description")
                    })

        return checkpoints

    def list_runs(self) -> List[Dict[str, Any]]:
        """List all runs with checkpoint information."""
        runs = []
        for run_dir in sorted(self.checkpoint_dir.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                continue

            checkpoints = self.list_checkpoints(run_dir.name)
            runs.append({
                "run_id": run_dir.name,
                "created": datetime.fromtimestamp(run_dir.stat().st_ctime).isoformat(),
                "checkpoint_count": len(checkpoints),
                "latest_stage": checkpoints[-1]["stage"] if checkpoints else None
            })

        return runs

    def get_latest_checkpoint_for_stage(
        self,
        stage: str,
        run_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Get the latest checkpoint for a specific stage.

        Args:
            stage: Stage name to find
            run_id: Run ID to search in

        Returns:
            Checkpoint data or None
        """
        checkpoints = self.list_checkpoints(run_id)

        for cp in reversed(checkpoints):
            if cp["stage"] == stage:
                return self.load_checkpoint(cp["checkpoint_id"], run_id)

        return None

    def _cleanup_old_checkpoints(self) -> None:
        """Remove old checkpoints beyond max_checkpoints."""
        checkpoints = sorted(
            self.run_dir.iterdir(),
            key=lambda x: x.stat().st_mtime
        )

        while len(checkpoints) > self.max_checkpoints:
            oldest = checkpoints.pop(0)
            if oldest.is_dir():
                shutil.rmtree(oldest)
                logger.info(f"Removed old checkpoint: {oldest.name}")

    def delete_checkpoint(self, checkpoint_id: str, run_id: Optional[str] = None) -> bool:
        """Delete a specific checkpoint."""
        run_dir = self.checkpoint_dir / (run_id or self.current_run_id)
        checkpoint_path = run_dir / checkpoint_id

        if checkpoint_path.exists():
            shutil.rmtree(checkpoint_path)
            logger.info(f"Deleted checkpoint: {checkpoint_id}")
            return True
        return False

    def delete_run(self, run_id: str) -> bool:
        """Delete an entire run and all its checkpoints."""
        run_dir = self.checkpoint_dir / run_id

        if run_dir.exists():
            shutil.rmtree(run_dir)
            logger.info(f"Deleted run: {run_id}")
            return True
        return False

    def resume_from_checkpoint(
        self,
        checkpoint_id: Optional[str] = None,
        run_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Resume from a checkpoint, setting up the current run to continue.

        Args:
            checkpoint_id: Checkpoint to resume from (latest if None)
            run_id: Run to resume from (current if None)

        Returns:
            Checkpoint data to restore, or None
        """
        checkpoint = self.load_checkpoint(checkpoint_id, run_id)

        if checkpoint:
            # Update current run ID to continue the previous run
            if run_id and run_id != self.current_run_id:
                self.current_run_id = run_id
                self.run_dir = self.checkpoint_dir / run_id

            logger.info(f"Resuming from checkpoint: {checkpoint.get('checkpoint_id')}")

        return checkpoint


class CheckpointContext:
    """
    Context manager for automatic checkpointing around operations.

    Usage:
        with CheckpointContext(manager, "training", "Training XGBoost model") as ctx:
            # ... do training ...
            ctx.add_artifact("model", trained_model)
    """

    def __init__(
        self,
        manager: CheckpointManager,
        stage: str,
        description: str,
        auto_checkpoint_on_exit: bool = True
    ):
        self.manager = manager
        self.stage = stage
        self.description = description
        self.auto_checkpoint = auto_checkpoint_on_exit
        self.artifacts: Dict[str, Any] = {}
        self.state: Dict[str, Any] = {}

    def add_artifact(self, name: str, data: Any) -> None:
        """Add a data artifact to be checkpointed."""
        self.artifacts[name] = data

    def update_state(self, **kwargs) -> None:
        """Update the pipeline state."""
        self.state.update(kwargs)

    def __enter__(self) -> 'CheckpointContext':
        logger.info(f"Starting stage: {self.stage}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            # An exception occurred - save error checkpoint
            self.manager.save_checkpoint(
                stage=f"{self.stage}_error",
                description=f"Error in {self.stage}: {exc_val}",
                pipeline_state=self.state,
                data_artifacts=self.artifacts,
                metadata={"error": str(exc_val), "error_type": str(exc_type)}
            )
            logger.error(f"Error checkpoint saved for stage: {self.stage}")
        elif self.auto_checkpoint:
            # Success - save normal checkpoint
            self.manager.save_checkpoint(
                stage=self.stage,
                description=self.description,
                pipeline_state=self.state,
                data_artifacts=self.artifacts
            )

        return False  # Don't suppress exceptions
