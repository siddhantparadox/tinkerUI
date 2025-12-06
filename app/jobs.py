"""
Job management for background training processes.
"""
import json
import os
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .config import TrainingProjectSpec


# Registry path for persisting job state
JOB_REGISTRY_PATH = "/workspace/logs/jobs.json"


@dataclass
class Job:
    """Represents a training job."""
    
    job_id: str
    project_spec: dict
    log_dir: str
    pid: Optional[int] = None
    status: str = "QUEUED"  # QUEUED, RUNNING, COMPLETED, FAILED
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    exit_code: Optional[int] = None
    error_message: Optional[str] = None


def _ensure_registry_dir():
    """Ensure the registry directory exists."""
    registry_dir = os.path.dirname(JOB_REGISTRY_PATH)
    if registry_dir:
        os.makedirs(registry_dir, exist_ok=True)


def _load_jobs() -> Dict[str, Job]:
    """Load jobs from the registry file."""
    if not os.path.exists(JOB_REGISTRY_PATH):
        return {}
    try:
        with open(JOB_REGISTRY_PATH, "r") as f:
            raw = json.load(f)
        return {k: Job(**v) for k, v in raw.items()}
    except (json.JSONDecodeError, TypeError):
        return {}


def _save_jobs(jobs: Dict[str, Job]) -> None:
    """Save jobs to the registry file."""
    _ensure_registry_dir()
    serializable = {k: asdict(v) for k, v in jobs.items()}
    with open(JOB_REGISTRY_PATH, "w") as f:
        json.dump(serializable, f, indent=2)


def start_job(spec: TrainingProjectSpec) -> Job:
    """
    Start a new training job.
    
    Args:
        spec: TrainingProjectSpec for the training run
        
    Returns:
        Job instance with job details
    """
    jobs = _load_jobs()
    job_id = spec.project_id
    log_dir = spec.resolved_log_dir()
    os.makedirs(log_dir, exist_ok=True)

    # Save spec to file
    spec_path = os.path.join(log_dir, "project_spec.json")
    with open(spec_path, "w") as f:
        f.write(spec.model_dump_json(indent=2))

    # Launch training as subprocess
    cmd = ["python", "-m", "app.training_runner", "--spec", spec_path]
    stdout_path = os.path.join(log_dir, "train_stdout.log")
    stderr_path = os.path.join(log_dir, "train_stderr.log")

    try:
        out_f = open(stdout_path, "w")
        err_f = open(stderr_path, "w")
        proc = subprocess.Popen(
            cmd,
            stdout=out_f,
            stderr=err_f,
            cwd="/workspace" if os.path.exists("/workspace") else os.getcwd()
        )

        job = Job(
            job_id=job_id,
            project_spec=spec.model_dump(mode="json"),
            log_dir=log_dir,
            pid=proc.pid,
            status="RUNNING",
            started_at=time.time(),
        )
    except Exception as e:
        job = Job(
            job_id=job_id,
            project_spec=spec.model_dump(mode="json"),
            log_dir=log_dir,
            status="FAILED",
            error_message=str(e),
            finished_at=time.time(),
        )

    jobs[job_id] = job
    _save_jobs(jobs)
    return job


def get_job(job_id: str) -> Optional[Job]:
    """Get a specific job by ID."""
    jobs = _load_jobs()
    return jobs.get(job_id)


def get_all_jobs() -> List[Job]:
    """Get all jobs, sorted by creation time (newest first)."""
    jobs = _load_jobs()
    return sorted(jobs.values(), key=lambda j: j.created_at, reverse=True)


def refresh_status() -> Dict[str, Job]:
    """
    Refresh status of all running jobs.
    
    Returns:
        Updated jobs dictionary
    """
    jobs = _load_jobs()
    
    for job in jobs.values():
        if job.status == "RUNNING" and job.pid is not None:
            try:
                # Check if process still alive (UNIX-style)
                os.kill(job.pid, 0)
            except OSError:
                # Process is dead - check exit status
                job.status = "COMPLETED"
                job.finished_at = time.time()
                
                # Try to read exit code from a status file if available
                exit_file = os.path.join(job.log_dir, ".exit_code")
                if os.path.exists(exit_file):
                    try:
                        with open(exit_file) as f:
                            job.exit_code = int(f.read().strip())
                            if job.exit_code != 0:
                                job.status = "FAILED"
                    except (ValueError, IOError):
                        pass
    
    _save_jobs(jobs)
    return jobs


def stop_job(job_id: str) -> bool:
    """
    Stop a running job.
    
    Args:
        job_id: ID of the job to stop
        
    Returns:
        True if job was stopped, False otherwise
    """
    jobs = _load_jobs()
    job = jobs.get(job_id)
    
    if not job or not job.pid:
        return False
    
    if job.status != "RUNNING":
        return False
    
    try:
        os.kill(job.pid, signal.SIGTERM)
        job.status = "FAILED"
        job.finished_at = time.time()
        job.error_message = "Stopped by user"
        _save_jobs(jobs)
        return True
    except OSError:
        return False


def delete_job(job_id: str, delete_logs: bool = True) -> bool:
    """
    Delete a job permanently from the registry.
    
    Args:
        job_id: ID of the job to delete
        delete_logs: If True, also delete the log directory
        
    Returns:
        True if job was deleted, False otherwise
    """
    import shutil
    
    jobs = _load_jobs()
    job = jobs.get(job_id)
    
    if not job:
        return False
    
    # Stop the job if it's running
    if job.status == "RUNNING" and job.pid:
        try:
            os.kill(job.pid, signal.SIGTERM)
        except OSError:
            pass
    
    # Delete log directory if requested
    if delete_logs and job.log_dir and os.path.exists(job.log_dir):
        try:
            shutil.rmtree(job.log_dir)
        except Exception:
            pass
    
    # Remove from registry
    del jobs[job_id]
    _save_jobs(jobs)
    return True


def get_job_logs(job_id: str, log_type: str = "stdout", tail: int = 100) -> str:
    """
    Get logs for a job.
    
    Args:
        job_id: Job ID
        log_type: "stdout" or "stderr"
        tail: Number of lines to return from the end
        
    Returns:
        Log content as string
    """
    job = get_job(job_id)
    if not job:
        return "Job not found"
    
    log_file = os.path.join(
        job.log_dir,
        f"train_{log_type}.log"
    )
    
    if not os.path.exists(log_file):
        return f"Log file not found: {log_file}"
    
    try:
        with open(log_file, "r") as f:
            lines = f.readlines()
            return "".join(lines[-tail:])
    except IOError as e:
        return f"Error reading logs: {e}"


def format_jobs_for_display() -> List[Dict]:
    """
    Format jobs for display in the Gradio UI.
    
    Returns:
        List of job dicts formatted for a dataframe
    """
    refresh_status()
    jobs = get_all_jobs()
    
    rows = []
    for job in jobs:
        spec = job.project_spec
        rows.append({
            "ID": job.job_id,
            "Name": spec.get("name", "Unknown"),
            "Model": spec.get("base_model", {}).get("name", "Unknown"),
            "Status": job.status,
            "Started": time.strftime("%Y-%m-%d %H:%M", time.localtime(job.started_at)) if job.started_at else "-",
            "Duration": _format_duration(job.started_at, job.finished_at) if job.started_at else "-",
        })
    
    return rows


def _format_duration(start: Optional[float], end: Optional[float]) -> str:
    """Format duration between timestamps."""
    if not start:
        return "-"
    
    end_time = end or time.time()
    duration = int(end_time - start)
    
    if duration < 60:
        return f"{duration}s"
    elif duration < 3600:
        return f"{duration // 60}m {duration % 60}s"
    else:
        hours = duration // 3600
        mins = (duration % 3600) // 60
        return f"{hours}h {mins}m"
