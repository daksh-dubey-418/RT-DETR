"""
Model Versioning for MLflow Model Registry

Uses the new MLflow 2.9+ API without deprecated stages.
Instead of stages, uses:
- Model Aliases (e.g., "champion", "challenger", "staging")
- Tags for lifecycle management
- Version descriptions
"""

from typing import List, Dict, Optional
from mlflow.tracking import MlflowClient
from mlflow.entities.model_registry import ModelVersion
import warnings

from ..config.settings import get_settings


class ModelVersioning:
    """
    Modern version manager using MLflow 2.9+ API
    
    Replaces deprecated stages with:
    - Aliases: champion, challenger, staging, archived
    - Tags: lifecycle_stage, deployment_status
    - Descriptions: Rich metadata
    """
    
    # Modern aliases (replacing old stages)
    ALIAS_CHAMPION = "champion"      # Replaces "Production"
    ALIAS_CHALLENGER = "challenger"  # For A/B testing
    ALIAS_STAGING = "staging"        # Replaces "Staging"
    ALIAS_ARCHIVED = "archived"      # Replaces "Archived"
    
    def __init__(self, tracking_uri: Optional[str] = None):
        """
        Initialize Model Versioning
        
        Args:
            tracking_uri: MLflow tracking server URI (overrides .env if provided)
        """
        settings = get_settings()
        tracking_uri = tracking_uri or settings.tracking_uri
        self.client = MlflowClient(tracking_uri=tracking_uri)
    
    def get_latest_version(self, model_name: str) -> Optional[ModelVersion]:
        """
        Get latest version of a model
        
        Args:
            model_name: Registered model name
            
        Returns:
            Latest ModelVersion or None
        """
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            if versions:
                versions.sort(key=lambda x: int(x.version), reverse=True)
                return versions[0]
            return None
        except Exception as e:
            print(f"⚠ Warning: Could not get latest version: {e}")
            return None
    
    def get_version_by_alias(
        self,
        model_name: str,
        alias: str
    ) -> Optional[ModelVersion]:
        """
        Get model version by alias (modern approach)
        
        Args:
            model_name: Registered model name
            alias: Alias name (champion/challenger/staging/archived)
            
        Returns:
            ModelVersion or None
        """
        try:
            # Get model version by alias
            version = self.client.get_model_version_by_alias(model_name, alias)
            return version
        except Exception as e:
            print(f"⚠ Warning: Could not get version by alias '{alias}': {e}")
            return None
    
    def set_alias(
        self,
        model_name: str,
        version: str,
        alias: str
    ) -> bool:
        """
        Set alias for a model version (modern approach)
        
        Args:
            model_name: Registered model name
            version: Version number
            alias: Alias to set (champion/challenger/staging/archived)
            
        Returns:
            True if successful
        """
        try:
            self.client.set_registered_model_alias(
                name=model_name,
                alias=alias,
                version=version
            )
            print(f"✓ Set alias '{alias}' for version {version}")
            return True
        except Exception as e:
            print(f"⚠ Warning: Could not set alias: {e}")
            return False
    
    def delete_alias(
        self,
        model_name: str,
        alias: str
    ) -> bool:
        """
        Delete alias from model
        
        Args:
            model_name: Registered model name
            alias: Alias to delete
            
        Returns:
            True if successful
        """
        try:
            self.client.delete_registered_model_alias(
                name=model_name,
                alias=alias
            )
            print(f"✓ Deleted alias '{alias}'")
            return True
        except Exception as e:
            print(f"⚠ Warning: Could not delete alias: {e}")
            return False
    
    def promote_to_champion(
        self,
        model_name: str,
        version: str,
        archive_previous: bool = True
    ) -> bool:
        """
        Promote a version to champion (production)
        
        Args:
            model_name: Registered model name
            version: Version to promote
            archive_previous: Whether to archive previous champion
            
        Returns:
            True if successful
        """
        print(f"\nPromoting version {version} to Champion (Production)...")
        
        try:
            # Archive previous champion if requested
            if archive_previous:
                try:
                    previous_champion = self.get_version_by_alias(model_name, self.ALIAS_CHAMPION)
                    if previous_champion:
                        # Move to archived
                        self.set_alias(model_name, previous_champion.version, self.ALIAS_ARCHIVED)
                        # Remove champion alias
                        self.delete_alias(model_name, self.ALIAS_CHAMPION)
                        print(f"  Archived previous champion: version {previous_champion.version}")
                except:
                    pass  # No previous champion
            
            # Set new champion
            success = self.set_alias(model_name, version, self.ALIAS_CHAMPION)
            
            if success:
                # Add tags
                self.client.set_model_version_tag(
                    name=model_name,
                    version=version,
                    key="lifecycle_stage",
                    value="production"
                )
                self.client.set_model_version_tag(
                    name=model_name,
                    version=version,
                    key="deployment_status",
                    value="active"
                )
            
            return success
            
        except Exception as e:
            print(f"⚠ Warning: Could not promote to champion: {e}")
            return False
    
    def promote_to_staging(
        self,
        model_name: str,
        version: str
    ) -> bool:
        """
        Promote a version to staging
        
        Args:
            model_name: Registered model name
            version: Version to promote
            
        Returns:
            True if successful
        """
        print(f"\nPromoting version {version} to Staging...")
        
        success = self.set_alias(model_name, version, self.ALIAS_STAGING)
        
        if success:
            # Add tags
            self.client.set_model_version_tag(
                name=model_name,
                version=version,
                key="lifecycle_stage",
                value="staging"
            )
        
        return success
    
    def get_champion_model(self, model_name: str) -> Optional[ModelVersion]:
        """
        Get current champion (production) model version
        
        Args:
            model_name: Registered model name
            
        Returns:
            Champion ModelVersion or None
        """
        return self.get_version_by_alias(model_name, self.ALIAS_CHAMPION)
    
    def get_staging_model(self, model_name: str) -> Optional[ModelVersion]:
        """
        Get current staging model version
        
        Args:
            model_name: Registered model name
            
        Returns:
            Staging ModelVersion or None
        """
        return self.get_version_by_alias(model_name, self.ALIAS_STAGING)
    
    def list_all_versions(self, model_name: str) -> List[ModelVersion]:
        """
        List all versions of a model
        
        Args:
            model_name: Registered model name
            
        Returns:
            List of ModelVersion objects
        """
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            versions.sort(key=lambda x: int(x.version), reverse=True)
            return versions
        except Exception as e:
            print(f"⚠ Warning: Could not list versions: {e}")
            return []
    
    def compare_versions(
        self,
        model_name: str,
        version1: str,
        version2: str
    ) -> Dict[str, any]:
        """
        Compare two model versions
        
        Args:
            model_name: Registered model name
            version1: First version number
            version2: Second version number
            
        Returns:
            Comparison dictionary
        """
        try:
            v1 = self.client.get_model_version(model_name, version1)
            v2 = self.client.get_model_version(model_name, version2)
            
            # Get aliases for each version
            v1_aliases = self._get_version_aliases(model_name, version1)
            v2_aliases = self._get_version_aliases(model_name, version2)
            
            comparison = {
                "version1": {
                    "version": v1.version,
                    "aliases": v1_aliases,
                    "created": v1.creation_timestamp,
                    "run_id": v1.run_id,
                },
                "version2": {
                    "version": v2.version,
                    "aliases": v2_aliases,
                    "created": v2.creation_timestamp,
                    "run_id": v2.run_id,
                }
            }
            
            return comparison
            
        except Exception as e:
            print(f"⚠ Warning: Could not compare versions: {e}")
            return {}
    
    def _get_version_aliases(self, model_name: str, version: str) -> List[str]:
        """Get all aliases for a version"""
        try:
            model = self.client.get_registered_model(model_name)
            aliases = []
            if hasattr(model, 'aliases') and model.aliases:
                for alias, alias_version in model.aliases.items():
                    if alias_version == version:
                        aliases.append(alias)
            return aliases
        except:
            return []


# Backward compatibility wrapper
class VersionManager(ModelVersioning):
    """
    Backward compatible version manager
    
    Provides old stage-based API but uses new aliases internally
    """
    
    def transition_version_stage(
        self,
        model_name: str,
        version: str,
        stage: str,
        archive_existing: bool = True
    ) -> bool:
        """
        Transition model version to a stage (backward compatible)
        
        Maps old stages to new aliases:
        - Production → champion
        - Staging → staging
        - Archived → archived
        
        Args:
            model_name: Registered model name
            version: Version number
            stage: Target stage (Production/Staging/Archived)
            archive_existing: Whether to archive existing versions
            
        Returns:
            True if successful
        """
        # Map old stages to new aliases
        stage_to_alias = {
            "Production": self.ALIAS_CHAMPION,
            "Staging": self.ALIAS_STAGING,
            "Archived": self.ALIAS_ARCHIVED,
            "None": None
        }
        
        alias = stage_to_alias.get(stage)
        
        if alias is None:
            print(f"  Stage '{stage}' maps to no alias (removing all aliases)")
            return True
        
        if alias == self.ALIAS_CHAMPION:
            return self.promote_to_champion(model_name, version, archive_existing)
        elif alias == self.ALIAS_STAGING:
            return self.promote_to_staging(model_name, version)
        else:
            return self.set_alias(model_name, version, alias)
    
    def get_version_by_stage(
        self,
        model_name: str,
        stage: str
    ) -> Optional[ModelVersion]:
        """
        Get model version by stage (backward compatible)
        
        Args:
            model_name: Registered model name
            stage: Stage name (Production/Staging/Archived)
            
        Returns:
            ModelVersion or None
        """
        stage_to_alias = {
            "Production": self.ALIAS_CHAMPION,
            "Staging": self.ALIAS_STAGING,
            "Archived": self.ALIAS_ARCHIVED
        }
        
        alias = stage_to_alias.get(stage)
        if alias:
            return self.get_version_by_alias(model_name, alias)
        return None
    
    def get_production_model(self, model_name: str) -> Optional[ModelVersion]:
        """Get production model (backward compatible)"""
        return self.get_champion_model(model_name)
    
    def promote_to_production(
        self,
        model_name: str,
        version: str,
        archive_previous: bool = True
    ) -> bool:
        """Promote to production (backward compatible)"""
        return self.promote_to_champion(model_name, version, archive_previous)
