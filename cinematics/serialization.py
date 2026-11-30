from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .constants import Colors
from .geometry import Bati2D, Point2D, Segment2D, Structure2D
from .joints import (
    Liaison,
    LiaisonEncastrement2D,
    LiaisonGlissiere2D,
    LiaisonPivot2D,
    LiaisonPivotGlissant2D,
)
from .mechanism import Mechanism
from .motors import Motor, MotorLinear2D, MotorRotatif2D


def mechanism_to_dict(meca: Mechanism) -> dict[str, Any]:

    # Pour savoir si déjà serialisé
    point_to_id: dict[int, str] = {}
    segment_to_id: dict[int, str] = {}
    structure_to_id: dict[int, str] = {}

    # Donné à sauvegarger
    points_data: list[dict[str, Any]] = []
    segments_data: list[dict[str, Any]] = []
    structures_data: list[dict[str, Any]] = []

    def register_point(pt: Point2D) -> str:
        obj_id = id(pt) 
        if obj_id not in point_to_id :
            pt_id = f'pt_{len(point_to_id)}'
            point_to_id[obj_id] = pt_id
            points_data.append(
                {
                    'id': pt_id,
                    'name': pt.name,
                    'x': float(pt.x),
                    'y': float(pt.y)
                }
            )

        return point_to_id[obj_id]

    def register_segment(seg: Segment2D) -> str: 
        obj_id = id(seg)
        if obj_id not in segment_to_id : 
            pt_1 = register_point(seg.point1)
            pt_2 = register_point(seg.point2)
            seg_id = f'seg_{len(segment_to_id)}'
            segment_to_id[obj_id] = seg_id
            segments_data.append(
                {
                    'id': seg_id,
                    'point1': pt_1,
                    'point2': pt_2,
                    'color': seg.color
                }
            )

        return segment_to_id[obj_id]

    def register_structure(st: Structure2D) -> str:
        obj_id = id(st)
        if obj_id not in structure_to_id:
            seg_id = [register_segment(seg) for seg in st.segments]
            st_id = f'st_{len(structure_to_id)}'
            structure_to_id[obj_id] = st_id
            structures_data.append(
                {
                    'id': st_id,
                    'name': st.name,
                    'segments': seg_id,
                    'color': st.color
                }
            )

        return structure_to_id[obj_id]

    # 1. Enregistrement du bati et des structures mobiles
    bati_st_id = register_structure(meca.bati.bati)
    for st in meca.structures :
        register_structure(st)

    # 2. Enregistrement des data du bati
    bati_data: dict[str, Any] = {
        'bati': bati_st_id,
        'point': register_point(meca.bati.point_jonction),
        'orientation': getattr(meca.bati, 'orientation', 'x'),
        'inverser': getattr(meca.bati, 'inverser', False),
        'color': getattr(meca.bati, 'color', Colors.BLACK)
    }

    # 3. Enregistrement des data des liaisons
    liaisons_data: list[dict[str, Any]] = []
    for liaison in meca.liaisons:
        if isinstance(liaison, (LiaisonPivot2D, LiaisonEncastrement2D)):
            liaisons_data.append(
                {
                    'type': liaison.__class__.__name__,
                    'structure1': register_structure(liaison.structure1),
                    'structure2': register_structure(liaison.structure2),
                    'point1': register_point(liaison.point1),
                    'point2': register_point(liaison.point2)
                }
            )
        elif isinstance(liaison, (LiaisonGlissiere2D, LiaisonPivotGlissant2D)):
            liaisons_data.append(
                {
                    'type': liaison.__class__.__name__,
                    'structure_rail': register_structure(liaison.structure_rail),
                    'structure_mobile': register_structure(liaison.structure_mobile),
                    'segment_directeur': register_segment(liaison.segment_directeur),
                    'point_coulissant': register_point(liaison.point_coulissant)
                }
            )
        else : 
            raise TypeError(f'{liaison.__class__.__name__} n\'est pas une liaison')

    # 4. Enregistrement des data des moteurs
    motors_data: list[dict[str, Any]] = []
    for motor in meca.motors:
        if isinstance(motor, MotorRotatif2D):
            motors_data.append(
                {
                    'type': motor.__class__.__name__,
                    'segment': register_segment(motor.segment),
                    'angle_initial': motor.target_angle,
                    'vitesse_angulaire': motor.vitesse,
                    'angle_min': motor.val_min,
                    'angle_max': motor.val_max
                }
            )
        elif isinstance(motor, MotorLinear2D):
            motors_data.append(
                {
                    'type': motor.__class__.__name__,
                    'point1': register_point(motor.point1),
                    'point2': register_point(motor.point2),
                    'course_initial': motor.target_length,
                    'vitesse_lineaire': motor.vitesse,
                    'course_min': motor.val_min,
                    'course_max': motor.val_max
                }
            )
        else : 
            raise TypeError(f'{motor.__class__.__name__} n\'est pas un moteur')

    return {
        'name': meca.name,
        'points': points_data,
        'segments': segments_data,
        'structures': structures_data,
        'bati': bati_data,
        'liaisons': liaisons_data,
        'moteurs': motors_data,
        'rayon_liaison': meca.rayon_liaison,
        'tolerance' : meca.tolerance
    }

def mechanism_from_dict(data: dict[str, Any]) -> Mechanism:

    # 1. Points
    points_by_id: dict[str, Point2D] = {}
    for pt in data['points'] : 
        pt_id = pt['id']
        points_by_id[pt_id] = Point2D(pt['x'], pt['y'], name=pt['name'])

    # 2. Segments
    segments_by_id: dict[str, Segment2D] = {}
    for seg in data['segments'] : 
        seg_id = seg['id']
        segments_by_id[seg_id] = Segment2D(
            points_by_id[seg['point1']], 
            points_by_id[seg['point2']], 
            color = seg['color'] 
        )

    # 3. Structures
    structures_by_id: dict[str, Structure2D] = {}
    for st in data['structures']:
        st_id = st['id']
        list_segment = [segments_by_id[seg_id] for seg_id in st['segments']]
        structures_by_id[st_id] = Structure2D(
            *list_segment,
            name = st['name'],
            color = st['color']
        )

    # 4. Bati 
    bati_info = data['bati']
    bati_st_id = bati_info['bati']
    bati = Bati2D(
        structures_by_id[bati_st_id],
        points_by_id[bati_info['point']],
        orientation = bati_info['orientation'],
        inverser = bati_info['inverser'],
        color = bati_info['color']
    )

    # 5. Liste structure mobile
    structures = [
        st for st_id, st in structures_by_id.items() if st_id != bati_st_id
    ]

    # 6. Liaisons
    type_liaisons: dict[str, Any] = {
        "LiaisonPivotGlissant2D": LiaisonPivotGlissant2D,
        "LiaisonPivot2D": LiaisonPivot2D,
        "LiaisonGlissiere2D": LiaisonGlissiere2D,
        "LiaisonEncastrement2D": LiaisonEncastrement2D
    }

    liaisons: list[Liaison] = []
    for liaison in data['liaisons']: 
        if liaison['type'] == "LiaisonEncastrement2D":
            liaisons.append(
                LiaisonEncastrement2D(
                    structures_by_id[liaison['structure1']],
                    structures_by_id[liaison['structure2']],
                    points_by_id[liaison['point1']],
                    points_by_id[liaison['point2']],
                )
            )
        elif liaison['type'] == "LiaisonPivot2D":
            liaisons.append(
                LiaisonPivot2D(
                    structures_by_id[liaison['structure1']],
                    structures_by_id[liaison['structure2']],
                    points_by_id[liaison['point1']],
                    points_by_id[liaison['point2']],
                )
            )
        elif liaison['type'] == "LiaisonGlissiere2D":
            liaisons.append(
                LiaisonGlissiere2D(
                    structures_by_id[liaison['structure_rail']],
                    structures_by_id[liaison['structure_mobile']],
                    segments_by_id[liaison['segment_directeur']],
                    points_by_id[liaison['point_coulissant']]
                )
            )
        elif liaison['type'] == "LiaisonPivotGlissant2D":
            liaisons.append(
                LiaisonPivotGlissant2D(
                    structures_by_id[liaison['structure_rail']],
                    structures_by_id[liaison['structure_mobile']],
                    segments_by_id[liaison['segment_directeur']],
                    points_by_id[liaison['point_coulissant']]
                )
            )
        else : 
            raise TypeError(f'{liaison['type']} n\'est pas une liaison')

    # 7. Moteurs
    moteurs: list[Motor] = []
    for moteur in data['moteurs']:
        if moteur['type'] == "MotorLinear2D":
            moteurs.append(
                MotorLinear2D(
                    points_by_id[moteur['point1']],
                    points_by_id[moteur['point2']],
                    course_initial= moteur['course_initial'],
                    vitesse_lineaire= moteur['vitesse_lineaire'],
                    course_min= moteur['course_min'],
                    course_max= moteur['course_max']
                )
            )
        elif moteur['type'] == "MotorRotatif2D":
            moteurs.append(
                MotorRotatif2D(
                    segments_by_id[moteur['segment']],
                    angle_initial= moteur['angle_initial'],
                    vitesse_angulaire= moteur['vitesse_angulaire'],
                    angle_min= moteur['angle_min'],
                    angle_max= moteur['angle_max']
                )
            )
        else : 
            raise TypeError(f'{moteur['type']} n\'est pas un moteur')

    meca = Mechanism(
        bati= bati,
        structures= structures,
        liaisons= liaisons,
        motors= moteurs,
        name= data['name'],
        rayon_liaison= data['rayon_liaison'],
        tolerance= data['tolerance']
    )

    return meca

def save_mechanism_json(meca: Mechanism, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding="utf-8") as f:
        json.dump(mechanism_to_dict(meca), f, indent=4, ensure_ascii=False)

def load_mechanism_json(path: str | Path) -> Mechanism :
    path = Path(path)
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return mechanism_from_dict(data)

