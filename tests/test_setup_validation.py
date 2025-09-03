"""
Validation tests to ensure the testing infrastructure is properly set up.
"""
import pytest
import numpy as np
from pathlib import Path

# Try to import PyTorch, but make it optional for basic testing
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class TestInfrastructureSetup:
    """Test class to validate testing infrastructure setup."""

    def test_pytest_works(self):
        """Test that pytest is working correctly."""
        assert True

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_torch_import(self):
        """Test that PyTorch is properly installed and importable."""
        assert torch.__version__ is not None

    def test_numpy_import(self):
        """Test that NumPy is properly installed and importable."""
        assert np.__version__ is not None

    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit test marker works."""
        assert True

    @pytest.mark.integration  
    def test_integration_marker(self):
        """Test that integration test marker works."""
        assert True

    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow test marker works."""
        assert True

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_sample_tensor_fixture(self, sample_tensor):
        """Test the sample tensor fixture."""
        assert isinstance(sample_tensor, torch.Tensor)
        assert sample_tensor.shape == (2, 3, 4)

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_sample_image_tensor_fixture(self, sample_image_tensor):
        """Test the sample image tensor fixture."""
        assert isinstance(sample_image_tensor, torch.Tensor)
        assert sample_image_tensor.shape == (3, 224, 224)

    def test_temp_dir_fixture(self, temp_dir):
        """Test the temporary directory fixture."""
        assert isinstance(temp_dir, Path)
        assert temp_dir.exists()
        assert temp_dir.is_dir()

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_device_fixture(self, device):
        """Test the device fixture."""
        assert isinstance(device, torch.device)
        assert device.type in ["cpu", "cuda"]

    def test_mock_config_fixture(self, mock_config):
        """Test the mock configuration fixture."""
        assert isinstance(mock_config, dict)
        assert "learning_rate" in mock_config
        assert "batch_size" in mock_config

    @pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")
    def test_random_seed_fixture(self, random_seed):
        """Test the random seed fixture."""
        assert isinstance(random_seed, int)
        # Test reproducibility with PyTorch
        tensor1 = torch.randn(2, 2)
        torch.manual_seed(random_seed)
        tensor2 = torch.randn(2, 2)
        torch.manual_seed(random_seed)
        tensor3 = torch.randn(2, 2)
        assert torch.equal(tensor2, tensor3)

    def test_numpy_random_seed_fixture(self, random_seed):
        """Test the random seed fixture with NumPy."""
        assert isinstance(random_seed, int)
        # Test reproducibility with NumPy
        np.random.seed(random_seed)
        arr1 = np.random.randn(2, 2)
        np.random.seed(random_seed)
        arr2 = np.random.randn(2, 2)
        assert np.array_equal(arr1, arr2)


class TestCoverageAndReporting:
    """Test coverage and reporting functionality."""

    def test_coverage_tracked_function(self):
        """Test a function that should be tracked by coverage."""
        def sample_function():
            return "coverage test"
        
        result = sample_function()
        assert result == "coverage test"

    def test_pytest_mock_available(self):
        """Test that pytest-mock is available."""
        pytest_mock = pytest.importorskip("pytest_mock")
        assert pytest_mock is not None

    def test_coverage_available(self):
        """Test that coverage is available."""
        coverage = pytest.importorskip("coverage")
        assert coverage is not None


class TestBasicPythonFunctionality:
    """Test basic Python functionality to ensure environment is working."""

    def test_basic_math(self):
        """Test basic mathematical operations."""
        assert 2 + 2 == 4
        assert 3 * 4 == 12

    def test_list_operations(self):
        """Test list operations."""
        test_list = [1, 2, 3]
        test_list.append(4)
        assert len(test_list) == 4
        assert test_list[-1] == 4

    def test_dict_operations(self):
        """Test dictionary operations."""
        test_dict = {"a": 1, "b": 2}
        test_dict["c"] = 3
        assert len(test_dict) == 3
        assert test_dict["c"] == 3

    def test_file_io_with_temp_dir(self, temp_dir):
        """Test file I/O operations with temporary directory."""
        test_file = temp_dir / "test.txt"
        content = "Hello, testing!"
        
        # Write to file
        with open(test_file, "w") as f:
            f.write(content)
        
        # Read from file
        with open(test_file, "r") as f:
            read_content = f.read()
        
        assert read_content == content