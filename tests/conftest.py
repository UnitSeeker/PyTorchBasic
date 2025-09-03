"""
Shared pytest fixtures for the PyTorch learning project.
"""
import os
import tempfile
import shutil
from pathlib import Path
from typing import Generator, Dict, Any
import pytest
import numpy as np

# Try to import PyTorch, but make it optional
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_tensor():
    """Create a sample tensor for testing."""
    if TORCH_AVAILABLE:
        return torch.randn(2, 3, 4)
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture
def sample_image_tensor():
    """Create a sample image tensor (CHW format)."""
    if TORCH_AVAILABLE:
        return torch.randn(3, 224, 224)
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture
def sample_batch_images():
    """Create a batch of sample image tensors (NCHW format)."""
    if TORCH_AVAILABLE:
        return torch.randn(4, 3, 224, 224)
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture
def sample_labels():
    """Create sample classification labels."""
    if TORCH_AVAILABLE:
        return torch.randint(0, 10, (4,))
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture
def device():
    """Get the appropriate device (CPU/GPU) for testing."""
    if TORCH_AVAILABLE:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """Create a mock configuration dictionary."""
    return {
        "learning_rate": 0.001,
        "batch_size": 32,
        "epochs": 10,
        "num_classes": 10,
        "input_size": 224,
        "hidden_size": 128,
    }


@pytest.fixture
def sample_dataset_path(temp_dir: Path) -> Path:
    """Create a sample dataset directory structure."""
    dataset_path = temp_dir / "dataset"
    train_dir = dataset_path / "train"
    val_dir = dataset_path / "val"
    
    # Create class directories
    for split_dir in [train_dir, val_dir]:
        for class_name in ["class_0", "class_1"]:
            class_dir = split_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
    
    return dataset_path


@pytest.fixture
def random_seed():
    """Set random seeds for reproducible tests."""
    seed = 42
    np.random.seed(seed)
    if TORCH_AVAILABLE:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    return seed


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment before each test."""
    # Ensure deterministic behavior
    if TORCH_AVAILABLE:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    yield
    # Cleanup after test if needed
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def mock_model_state_dict():
    """Create a mock model state dictionary."""
    if TORCH_AVAILABLE:
        return {
            "fc.weight": torch.randn(10, 128),
            "fc.bias": torch.randn(10),
            "conv1.weight": torch.randn(32, 3, 3, 3),
            "conv1.bias": torch.randn(32),
        }
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture
def sample_checkpoint_path(temp_dir: Path, mock_model_state_dict) -> Path:
    """Create a sample checkpoint file."""
    if TORCH_AVAILABLE:
        checkpoint_path = temp_dir / "checkpoint.pth"
        checkpoint = {
            "model_state_dict": mock_model_state_dict,
            "optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 0.001}]},
            "epoch": 5,
            "loss": 0.123,
        }
        torch.save(checkpoint, checkpoint_path)
        return checkpoint_path
    else:
        pytest.skip("PyTorch not available")


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    """Get path to test data directory."""
    return Path(__file__).parent / "data"


# Marks for different test categories
pytest.fixture(scope="session", autouse=True)
def configure_test_markers():
    """Configure custom test markers."""
    pass