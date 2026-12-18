from pathlib import Path
import os
from huggingface_hub import hf_hub_download
import torch
import torch.nn as nn
from torchvision import models
from src.core.device import (
    describe_device,
    get_device,
)
from src.latent.attribute_to_wplus import ( load_attribute_to_wplus, )
from src.stylegan.loader import ( load_stylegan, )
from dotenv import load_dotenv

load_dotenv()
class Unified15AttributeEncoder(nn.Module):
    """
    Exact architecture used by the trained FinalV
    15-attribute encoder.

    Backbone:
        ResNet18

    Feature dimension:
        512

    Shared representation:
        512

    Continuous heads:
        9

    Categorical heads:
        6
    """

    def __init__(
        self,
        continuous_attributes: list[str],
        category_maps: dict,
    ):
        super().__init__()

        # -------------------------------------------------
        # Backbone
        # -------------------------------------------------

        backbone = models.resnet18(
            weights=None
        )

        feature_dim = backbone.fc.in_features

        if feature_dim != 512:
            raise RuntimeError(
                f"Unexpected ResNet18 feature dimension: "
                f"{feature_dim}"
            )

        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.feature_dim = feature_dim

        # -------------------------------------------------
        # Shared representation
        # -------------------------------------------------

        self.shared = nn.Sequential(
            nn.Linear(
                feature_dim,
                512,
            ),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
        )

        # -------------------------------------------------
        # Continuous heads
        # -------------------------------------------------

        self.continuous_heads = nn.ModuleDict()

        for attribute in continuous_attributes:

            self.continuous_heads[attribute] = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.10),
                nn.Linear(128, 1),
            )

        # -------------------------------------------------
        # Categorical heads
        # -------------------------------------------------

        self.categorical_heads = nn.ModuleDict()

        for attribute, metadata in category_maps.items():

            num_classes = int(
                metadata["num_classes"]
            )

            self.categorical_heads[attribute] = nn.Sequential(
                nn.Linear(512, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.10),
                nn.Linear(128, num_classes),
            )

    def forward(self, x: torch.Tensor) -> dict:

        features = self.backbone(x)

        shared = self.shared(features)

        continuous = {
            attribute: head(shared).squeeze(-1)
            for attribute, head
            in self.continuous_heads.items()
        }

        categorical = {
            attribute: head(shared)
            for attribute, head
            in self.categorical_heads.items()
        }

        return {
            "continuous": continuous,
            "categorical": categorical,
            "embedding": shared,
        }


class FinalVPaths:
    """
    Centralized filesystem paths for FinalV.
    """

    def __init__(
        self,
        root: str | Path,
    ):
        self.root = Path(root).resolve()

        self.stylegan_repo = (
            self.root
            / "stylegan2-ada-pytorch"
        )

        self.stylegan_checkpoint = (
            self.root
            / "models"
            / "stylegan"
            / "ffhq.pkl"
        )

        self.attribute_encoder_checkpoint = (
            self.root
            / "models"
            / "attribute_encoder"
            / "best_unified_15_attribute_encoder.pt"
        )

        self.attribute_to_wplus_checkpoint = (
            self.root
            / "models"
            / "attribute_to_wplus"
            / "best_attribute_to_wplus.pt"
        )

        self.all40_classifier_checkpoint = (
            self.root
            / "models"
            / "all40_classifier"
            / "celeba_all40_best.pt"
        )


class ModelManager:
    """
    Central production model manager.

    Loads:

        1. StyleGAN2-ADA FFHQ
        2. Unified 15-attribute encoder
        3. Attribute -> W+ predictor
    """

    def __init__(
        self,
        root: str | Path,
        device: str = "cuda",
    ):

        self.paths = FinalVPaths(root)

        self.device = get_device(device)

        self.stylegan = None
        self.attribute_encoder = None
        self.attribute_to_wplus = None
        self.all40_classifier = None

        self.attribute_metadata = None

    # =====================================================
    # PATH VALIDATION
    # =====================================================

    def validate_paths(self) -> None:

        required = {
            "StyleGAN repository":
                self.paths.stylegan_repo,

            "StyleGAN checkpoint":
                self.paths.stylegan_checkpoint,

            "Attribute encoder checkpoint":
                self.paths.attribute_encoder_checkpoint,

            "Attribute-to-W+ checkpoint":
                self.paths.attribute_to_wplus_checkpoint,
        }

        missing = []

        for name, path in required.items():

            if not path.exists():

                missing.append(
                    f"{name}: {path}"
                )

        if missing:

            raise FileNotFoundError(
                "Missing FinalV resources:\n\n"
                + "\n".join(missing)
            )


    # =====================================================
    # DOWNLOAD MODELS
    # =====================================================
    def download_model_checkpoints(self) -> None:
            """Download missing model checkpoints from private Hugging Face repo."""
    
            repo_id = os.getenv(
                "HF_MODEL_REPO",
                "Vishal081/Sketch-Generation"
            )
    
            token = os.getenv("HF_TOKEN")
    
            if not token:
                raise RuntimeError(
                    "HF_TOKEN environment variable is missing."
                )
    
            checkpoints = {
                self.paths.stylegan_checkpoint:
                    "stylegan/ffhq.pkl",
    
                self.paths.attribute_encoder_checkpoint:
                    "attribute_encoder/best_unified_15_attribute_encoder.pt",
    
                self.paths.attribute_to_wplus_checkpoint:
                    "attribute_to_wplus/best_attribute_to_wplus.pt",

                self.paths.all40_classifier_checkpoint:
                    "all40_classifier/celeba_all40_best.pt"
            }
    
            print("\nChecking Hugging Face model checkpoints...")
    
            for local_path, filename in checkpoints.items():
    
                if local_path.exists():
                    print(f"Already available: {filename}")
                    continue
    
                print(f"Downloading: {filename}")
    
                local_path.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )
    
                hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    token=token,
                    local_dir=str(self.paths.root / "models")
                )
    
                print(f"Downloaded: {filename}")
    
            print("All model checkpoints are available.")
    # =====================================================
    # ATTRIBUTE ENCODER
    # =====================================================

    def _load_attribute_encoder(self):

        checkpoint_path = (
            self.paths.attribute_encoder_checkpoint
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        if not isinstance(checkpoint, dict):
            raise RuntimeError(
                "Attribute encoder checkpoint must "
                "be a dictionary."
            )

        # -------------------------------------------------
        # Required metadata
        # -------------------------------------------------

        required_keys = [
            "model_state_dict",
            "continuous_attributes",
            "categorical_attributes",
            "category_maps",
            "model_architecture",
        ]

        missing = [
            key
            for key in required_keys
            if key not in checkpoint
        ]

        if missing:

            raise RuntimeError(
                "Attribute encoder checkpoint is missing "
                "required metadata:\n"
                + "\n".join(missing)
            )

        # -------------------------------------------------
        # Read metadata
        # -------------------------------------------------

        architecture = checkpoint[
            "model_architecture"
        ]

        continuous_attributes = checkpoint[
            "continuous_attributes"
        ]

        categorical_attributes = checkpoint[
            "categorical_attributes"
        ]

        category_maps = checkpoint[
            "category_maps"
        ]

        state_dict = checkpoint[
            "model_state_dict"
        ]

        # -------------------------------------------------
        # Validate architecture metadata
        # -------------------------------------------------

        if architecture.get("backbone") != "resnet18":

            raise RuntimeError(
                "Unsupported attribute encoder backbone: "
                f"{architecture.get('backbone')}"
            )

        if architecture.get("feature_dim") != 512:

            raise RuntimeError(
                "Unexpected attribute encoder "
                f"feature_dim: "
                f"{architecture.get('feature_dim')}"
            )

        if architecture.get("shared_dim") != 512:

            raise RuntimeError(
                "Unexpected attribute encoder "
                f"shared_dim: "
                f"{architecture.get('shared_dim')}"
            )

        if architecture.get("continuous_heads") != len(
            continuous_attributes
        ):

            raise RuntimeError(
                "Continuous head count mismatch."
            )

        if architecture.get("categorical_heads") != len(
            categorical_attributes
        ):

            raise RuntimeError(
                "Categorical head count mismatch."
            )

        # -------------------------------------------------
        # Validate category metadata
        # -------------------------------------------------

        for attribute in categorical_attributes:

            if attribute not in category_maps:

                raise RuntimeError(
                    f"Missing category map for "
                    f"'{attribute}'."
                )

            metadata = category_maps[attribute]

            if "num_classes" not in metadata:

                raise RuntimeError(
                    f"Category map for '{attribute}' "
                    f"does not contain num_classes."
                )

        # -------------------------------------------------
        # Reconstruct exact model
        # -------------------------------------------------

        model = Unified15AttributeEncoder(
            continuous_attributes=(
                continuous_attributes
            ),
            category_maps=category_maps,
        )

        # -------------------------------------------------
        # Strict checkpoint loading
        # -------------------------------------------------

        try:

            model.load_state_dict(
                state_dict,
                strict=True,
            )

        except RuntimeError as exc:

            raise RuntimeError(
                "Attribute encoder architecture does "
                "not match the trained checkpoint.\n\n"
                f"{exc}"
            ) from exc

        # -------------------------------------------------
        # Inference mode
        # -------------------------------------------------

        model.to(self.device)

        model.eval()

        for parameter in model.parameters():
            parameter.requires_grad_(False)

        # Save metadata for later production use.
        self.attribute_metadata = {
            "continuous_attributes":
                continuous_attributes,

            "categorical_attributes":
                categorical_attributes,

            "category_maps":
                category_maps,

            "image_size":
                checkpoint.get("image_size"),

            "architecture":
                architecture,
        }

        return model

    # =====================================================
    # LOAD ALL MODELS
    # =====================================================

    def load(self):

        self.download_model_checkpoints()
        self.validate_paths()

        print()
        print("=" * 72)
        print("FinalV — Production Model Foundation")
        print("=" * 72)

        print(
            f"Device: "
            f"{describe_device(self.device)}"
        )

        # =================================================
        # 1. STYLEGAN
        # =================================================

        print()
        print("[1/3] Loading StyleGAN FFHQ...")

        self.stylegan = load_stylegan(
            checkpoint_path=(
                self.paths.stylegan_checkpoint
            ),
            stylegan_repo=(
                self.paths.stylegan_repo
            ),
            device=self.device,
        )

        print(
            "StyleGAN loaded:"
            f" z_dim={self.stylegan.z_dim},"
            f" w_dim={self.stylegan.w_dim},"
            f" num_ws={self.stylegan.num_ws}"
        )

        # =================================================
        # 2. ATTRIBUTE ENCODER
        # =================================================

        print()
        print(
            "[2/3] Loading 15-attribute encoder..."
        )

        self.attribute_encoder = (
            self._load_attribute_encoder()
        )

        print(
            "Attribute encoder loaded:"
            f" {len(self.attribute_metadata['continuous_attributes'])}"
            " continuous +"
            f" {len(self.attribute_metadata['categorical_attributes'])}"
            " categorical attributes"
        )

        # =================================================
        # 3. ATTRIBUTE -> W+
        # =================================================

        print()
        print(
            "[3/3] Loading Attribute → W+..."
        )

        self.attribute_to_wplus = (
            load_attribute_to_wplus(
                checkpoint_path=(
                    self.paths
                    .attribute_to_wplus_checkpoint
                ),
                device=self.device,
            )
        )

        print(
            "Attribute → W+ loaded:"
            f" condition_dim="
            f"{self.attribute_to_wplus.condition_dim},"
            f" num_ws="
            f"{self.attribute_to_wplus.num_ws},"
            f" w_dim="
            f"{self.attribute_to_wplus.w_dim}"
        )

        # =================================================
        # FINAL VALIDATION
        # =================================================

        if self.stylegan.num_ws != 18:
            raise RuntimeError(
                "Unexpected StyleGAN num_ws."
            )

        if self.stylegan.w_dim != 512:
            raise RuntimeError(
                "Unexpected StyleGAN w_dim."
            )

        if self.attribute_to_wplus.condition_dim != 40:
            raise RuntimeError(
                "Unexpected Attribute → W+ "
                "condition dimension."
            )

        if self.attribute_to_wplus.num_ws != (
            self.stylegan.num_ws
        ):
            raise RuntimeError(
                "Attribute → W+ num_ws does not "
                "match StyleGAN."
            )

        if self.attribute_to_wplus.w_dim != (
            self.stylegan.w_dim
        ):
            raise RuntimeError(
                "Attribute → W+ w_dim does not "
                "match StyleGAN."
            )

        print()
        print("=" * 72)
        print("FINALV MODEL FOUNDATION: PASS")
        print("=" * 72)
        print()

        return self

    # =====================================================
    # STATUS
    # =====================================================

    def status(self) -> dict:

        return {
            "device": str(self.device),

            "stylegan_loaded":
                self.stylegan is not None,

            "attribute_encoder_loaded":
                self.attribute_encoder is not None,

            "attribute_to_wplus_loaded":
                self.attribute_to_wplus is not None,

            "continuous_attributes":
                (
                    self.attribute_metadata[
                        "continuous_attributes"
                    ]
                    if self.attribute_metadata
                    else None
                ),

            "categorical_attributes":
                (
                    self.attribute_metadata[
                        "categorical_attributes"
                    ]
                    if self.attribute_metadata
                    else None
                ),
        }