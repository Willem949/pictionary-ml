#!/usr/bin/env python3
"""
Script pour mettre à jour le modèle de 10 à 20 classes.
Conserve les poids des couches convolutionnelles et initialise une nouvelle couche de sortie.
"""
import sys
import os
import torch
import torch.nn as nn

# Ajouter le chemin du backend pour importer le modèle
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'backend'))
from utils.ml_predictor import DrawingClassifier


def update_model_to_new_classes(old_model_path, new_model_path, old_num_classes, new_num_classes):
    """
    Met à jour un modèle existant pour supporter un nouveau nombre de classes.
    
    Args:
        old_model_path: Chemin vers le modèle existant
        new_model_path: Chemin où sauvegarder le nouveau modèle
        old_num_classes: Nombre de classes de l'ancien modèle
        new_num_classes: Nouveau nombre de classes
    """
    print(f"🔄 Mise à jour du modèle de {old_num_classes} à {new_num_classes} classes...")
    
    # Charger l'ancien modèle
    print(f"📂 Chargement de l'ancien modèle depuis {old_model_path}")
    old_checkpoint = torch.load(old_model_path, map_location='cpu', weights_only=False)
    
    if isinstance(old_checkpoint, dict) and 'model_state_dict' in old_checkpoint:
        old_state_dict = old_checkpoint['model_state_dict']
        old_checkpoint_info = {
            'epoch': old_checkpoint.get('epoch', 0),
            'train_accuracy': old_checkpoint.get('train_accuracy', 0.0),
            'val_accuracy': old_checkpoint.get('val_accuracy', 0.0)
        }
    else:
        old_state_dict = old_checkpoint
        old_checkpoint_info = {}
    
    # Créer le nouveau modèle avec le nouveau nombre de classes
    print(f"🆕 Création du nouveau modèle avec {new_num_classes} classes")
    new_model = DrawingClassifier(num_classes=new_num_classes)
    new_state_dict = new_model.state_dict()
    
    # Copier tous les poids sauf la dernière couche (fc2)
    print("📋 Copie des poids des couches convolutionnelles et fc1...")
    transferred_keys = []
    skipped_keys = []
    
    for key, value in old_state_dict.items():
        # Ne pas copier fc2.weight et fc2.bias car les dimensions changent
        if key.startswith('fc2.'):
            skipped_keys.append(key)
            print(f"   ⏭️  {key}: dimensions incompatibles, sera initialisé aléatoirement")
        elif key in new_state_dict:
            if value.shape == new_state_dict[key].shape:
                new_state_dict[key] = value
                transferred_keys.append(key)
            else:
                skipped_keys.append(key)
                print(f"   ⚠️  {key}: dimensions différentes ({value.shape} vs {new_state_dict[key].shape})")
        else:
            skipped_keys.append(key)
            print(f"   ⚠️  {key}: clé non trouvée dans le nouveau modèle")
    
    # Charger les poids dans le nouveau modèle
    new_model.load_state_dict(new_state_dict)
    
    # Préparer le checkpoint à sauvegarder
    new_checkpoint = {
        'model_state_dict': new_model.state_dict(),
        'num_classes': new_num_classes,
        'epoch': old_checkpoint_info.get('epoch', 0),
        'train_accuracy': old_checkpoint_info.get('train_accuracy', 0.0),
        'val_accuracy': old_checkpoint_info.get('val_accuracy', 0.0),
        'updated_from': old_model_path,
        'note': f'Model updated from {old_num_classes} to {new_num_classes} classes. fc2 layer randomly initialized.'
    }
    
    # Sauvegarder le nouveau modèle
    print(f"💾 Sauvegarde du nouveau modèle dans {new_model_path}")
    torch.save(new_checkpoint, new_model_path)
    
    print(f"\n✅ Mise à jour terminée avec succès !")
    print(f"   • {len(transferred_keys)} couches transférées")
    print(f"   • {len(skipped_keys)} couches initialisées aléatoirement")
    print(f"\n⚠️  Note importante: Les nouvelles classes ({new_num_classes - old_num_classes} ajoutées) ne seront pas")
    print(f"   bien reconnues avant réentraînement du modèle avec des données pour ces classes.")


def main():
    # Chemins des modèles
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, '..', '..')
    saved_models_dir = os.path.join(project_root, 'ml_model', 'saved_models')
    
    old_model_path = os.path.join(saved_models_dir, 'best_model.pth')
    new_model_path = os.path.join(saved_models_dir, 'best_model_20classes.pth')
    backup_path = os.path.join(saved_models_dir, 'best_model_10classes_backup.pth')
    
    # Vérifier que l'ancien modèle existe
    if not os.path.exists(old_model_path):
        print(f"❌ Erreur: Modèle non trouvé à {old_model_path}")
        return 1
    
    # Faire une sauvegarde de l'ancien modèle
    print(f"💾 Création d'une sauvegarde de l'ancien modèle...")
    import shutil
    shutil.copy2(old_model_path, backup_path)
    print(f"   ✓ Sauvegardé dans {backup_path}")
    
    # Mettre à jour le modèle
    update_model_to_new_classes(
        old_model_path=old_model_path,
        new_model_path=new_model_path,
        old_num_classes=10,
        new_num_classes=20
    )
    
    # Remplacer l'ancien modèle par le nouveau
    print(f"\n🔄 Remplacement de best_model.pth par la version 20 classes...")
    shutil.move(new_model_path, old_model_path)
    print(f"   ✓ {old_model_path} mis à jour")
    
    print(f"\n🎉 Processus terminé ! Le modèle supporte maintenant 20 classes.")
    print(f"   • Ancien modèle (10 classes) sauvegardé dans: {backup_path}")
    print(f"   • Nouveau modèle (20 classes) actif dans: {old_model_path}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
