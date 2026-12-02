import numpy as np
import matplotlib.pyplot as plt
from math import pi, radians, atan2
from pathlib import Path

FILE = Path(__file__).absolute()
DIR = FILE.parent
PATH_DATA = DIR / "data"
PATH_MECHANISM = PATH_DATA / "mechanism"
PATH_CSV_EXPORT = PATH_DATA / "export"


PATH_STEPHEN_III = PATH_MECHANISM / "stephenIII.json"
PATH_BIELLE_MANIVELLE = PATH_MECHANISM / "bielle_manivelle.json"
PATH_LEVAGE_VERIN = PATH_MECHANISM / "levage_verin.json"



from cinematics.geometry import Point2D, Segment2D, Structure2D
from cinematics.joints import (
    Bati2D,
    LiaisonGlissiere2D,
    LiaisonPivot2D,
    LiaisonPivotGlissant2D,
)
from cinematics.mechanism import Mechanism
from cinematics.motors import MotionLaw, MotorRotatif2D
from cinematics.constants import Colors


def exemple_bielle_manivelle(save: bool = False) -> None:
    # 1. Définition des points (configuration initiale géométriquement cohérente)
    O = Point2D(0.0, 0.0, name="O")  # Pivot fixe de la manivelle
    A = Point2D(0.0, 2.0, name="A")  # Bout de la manivelle / pied de bielle
    B = Point2D(4.0, 0.0, name="B")  # Centre du coulisseau (glissière)

    # Points pour définir le rail horizontal (bâti)
    R = Point2D(8.0, 0.0, name="R2")

    # 2. Création des solides (Structures)
    # Note : pour que O appartienne à bati_rail, découpons le rail en [R1, O] et [O, R2] :
    bati_rail = Structure2D(Segment2D(O, R, color="black"), name="Bati", color="black")
    manivelle = Structure2D(
        Segment2D(O, A, color="royalblue"), name="Manivelle", color="royalblue"
    )
    bielle = Structure2D(
        Segment2D(A, B, color="crimson"), name="Bielle", color="crimson"
    )

    # 4. Définition du bati
    bati = Bati2D(bati_rail, R, orientation="x")

    # 3. Définition des liaisons
    liaisons = [
        LiaisonPivot2D(
            bati, manivelle, point1=O
        ),  # Pivot en O (nécessite O dans bati_rail, voir note ci-dessous)
        LiaisonPivot2D(manivelle, bielle, point1=A),  # Pivot en A
        LiaisonPivotGlissant2D(
            bati_rail, bielle, bati_rail.segments[0], point_coulissant=B
        ),
    ]

    # 4. Définition des moteurs
    motors = [MotorRotatif2D(manivelle.segments[0], pi / 2)]

    # 5. Création et affichage du mécanisme
    meca = Mechanism(
        bati=bati,
        structures=[manivelle, bielle],
        liaisons=liaisons,
        motors=motors,
        name="bielle_manivelle",
        rayon_liaison=0.2,
    )

    if save:
        path = PATH_DATA / f"{meca.name}.json"
        meca.to_json(path)

    _, ax = plt.subplots(figsize=(7, 7))

    anim = meca.animate(ax)

    plt.show()

def exemple_stephenIII(
    save: bool = False, bloc: bool = True, interval: bool = False
) -> None:
    # 1. Définition des points (configuration initiale géométriquement cohérente)
    O2 = Point2D(0, 0, name="O2")  # Pivot fixe de la manivelle
    O4 = Point2D(90, 0, name="O4")  # Pivot fixe du balancier
    O6 = Point2D(120, 0, name="O6")  # Origine fixe de l'axe de la glissière
    G6 = Point2D(320, 150, name="G6")  # Point directeur fixe de la glissière
    A = Point2D(0, 30, name="A")  # Bout de la manivelle
    B = Point2D(120, 40, name="B")  # Sommet inférieur du solide interimediaire
    C = Point2D(50, 120, name="C")  # Sommet superieur du solide interimediaire
    D = Point2D(160, 30, name="D")  # Centre du coulisseau

    # 2. Création des solides (Structures)
    # Note : pour que O appartienne à bati_rail, découpons le rail en [R1, O] et [O, R2] :
    S1 = Structure2D(Segment2D(O2, A), name="S1", color=Colors.BLUE)
    S2 = Structure2D(Segment2D(A, B), name="S2", color=Colors.GREEN)
    S3 = Structure2D(
        Segment2D(O4, B), Segment2D(B, C), Segment2D(O4, C), name="S3", color=Colors.RED
    )
    S4 = Structure2D(Segment2D(C, D), name="S4", color=Colors.PURPLE)

    # 4. Définition du bati
    rail = Segment2D(O6, G6)
    bati = Bati2D(
        Structure2D(
            Segment2D(O2, O4), Segment2D(O4, O6), rail, name="bati", color=Colors.BLACK
        ),
        O4,
        orientation="y",
    )

    # 3. Définition des liaisons
    liaisons = [
        LiaisonPivot2D(
            bati, S1, point1=O2
        ),  # Pivot en O2 (nécessite O dans bati_rail, voir note ci-dessous)
        LiaisonPivot2D(bati, S3, point1=O4),  # Pivot en O4
        LiaisonPivot2D(S1, S2, point1=A),  # Pivot en A
        LiaisonPivot2D(S2, S3, point1=B),  # Pivot en B
        LiaisonPivot2D(S3, S4, point1=C),  # Pivot en C
        LiaisonPivotGlissant2D(  # Glisière en D suivant [O6, G6]
            bati, S4, rail, D
        ),
    ]

    # 4. Définition des moteurs
    motors = [
        MotorRotatif2D(
            S1.segments[0],
            vitesse_angulaire=-pi / 4,
            angle_max=radians(99) if interval else None,
            angle_min=radians(43) if interval else None,
        )
    ]

    # 5. Création et affichage du mécanisme
    meca = Mechanism(
        bati=bati,
        structures=[S1, S2, S3, S4],
        liaisons=liaisons,
        motors=motors,
        name="stephenIII",
        rayon_liaison=5,
    )

    if save:
        path = PATH_DATA / f"{meca.name}.json"
        meca.to_json(path)

    _, ax = plt.subplots(figsize=(7, 7))

    anim = meca.animate(ax, bloquage=bloc)

    plt.show()

def animate_from_json(path: str | Path, bloc: bool = True) -> None:

    path = Path(path)
    meca = Mechanism.from_json(path)

    _, ax = plt.subplots(figsize=(7, 7))

    anim = meca.animate(ax, bloquage=bloc)

    plt.show()

def exemple_show_kinematics_trajectory():

    meca = Mechanism.from_json(PATH_STEPHEN_III)

    _, ax = plt.subplots(figsize=(7, 7))
    # Affiche les trajectoires de C et D en direct pendant l'animation tout en stockant les données
    anim = meca.animate(
        ax,
        dt=0.05,
        frames=200,
        bloquage=False,
        show_trajectories= [meca.point_from_name["C"], meca.point_from_name["D"]],
        show_kinematics= [meca.point_from_name["C"], meca.point_from_name["D"]],
        kinematics_value='pa',
        kinematics_composante="norm",
    )
    plt.show()


    # Une fois l'animation fermée, affiche les bilans complets d'un autre point (ex. C) :
    meca.show_trajectory(meca.point_from_name["C"], meca.point_from_name["D"])
    meca.show_kinematics(meca.point_from_name["C"], composante="x")
    plt.show()

def exemple_export_csv():

    meca = Mechanism.from_json(PATH_STEPHEN_III)

    path1 = PATH_CSV_EXPORT / "stephenson_cinematique_test.csv"
    path2 = PATH_CSV_EXPORT / "coulisseau_D_test.csv"

    meca.simulate()
    # 1. Exporter tous les points mobiles dans un CSV
    meca.simulate_to_csv(path1)

    # 2. Ou exporter uniquement une sélection de points (ex. C et D) avec séparateur virgule
    meca.simulate_to_csv(
        path2,
        points=[meca.point_from_name['C'], meca.point_from_name['D']], 
        liaisons= False,
        motors= False,
        value_kinematics= "all",
        value_composante= "all",
        delimiter=",")

def exemple_with_simulate():

    meca = Mechanism.from_json(PATH_STEPHEN_III) 

    meca.simulate(dt=0.05, frames=200, bloquage=False)

    _, ax = plt.subplots(figsize=(7, 7))
    anim = meca.animate(ax, trajectories=True)
    plt.show()

def exemple_with_label_vector():

    meca = Mechanism.from_json(PATH_STEPHEN_III)
    C = meca.point_from_name["C"]
    D = meca.point_from_name["D"]

    _, ax = plt.subplots(figsize=(8, 8))

    anim = meca.animate(
        ax,
        bloquage=False,
        show_trajectories=[C, D],
        show_labels=True,
        show_vectors=[C, D],
        vectors_composante='all',
        vectors_value="a",  # Affiche simultanément v et a
    )
    plt.show()

def exemple_show_one_frame():

    meca = Mechanism.from_json(PATH_STEPHEN_III)
    C = meca.point_from_name["C"]
    D = meca.point_from_name["D"]

    # 1. Affichage initial avant simulation
    meca.draw(show_labels=True)
    plt.show()

    # 2. Simulation puis affichage d'une frame précise (ex. frame 60 ou la dernière avec -1)
    meca.simulate(dt=0.05, frames=200, bloquage=False)
    ax = meca.draw(
        frame=60,
        show_labels=[C, D, meca.structures_by_name["S3"]],
        show_trajectories=[C, D],
        show_vectors=[C, D],
        vectors_value="all",
        vectors_composante=["x", "y", "norm"],
    )
    plt.show()

def exemple_motors(): 

    meca = Mechanism.from_json(PATH_BIELLE_MANIVELLE)
    manivelle = meca.structures_by_name['Manivelle'].segments[0]

    # 1. Loi sinusoïdale prête à l'emploi (oscillation de ±45° autour de 0 à 0.5 Hz)
    m1 = MotorRotatif2D(
        manivelle,
        vitesse_angulaire=0.0,
        law=MotionLaw.sinusoidal(q0=0.0, amplitude=np.pi / 4, frequence=0.5),
    )
    meca.motors = [m1]
    _, ax = plt.subplots(figsize=(7, 7))
    anim = meca.animate(ax)
    plt.show() 

    # 2. Loi polynomiale d'ordre 5 (déplacement lisse de L=1.0 à L=2.5 en 3 secondes)    
    m2 = MotorRotatif2D(
        manivelle, 
        law=MotionLaw.polynomial_5(q0=0, q1=2*pi, duration=3),
    )
    meca.motors = [m2]

    _, ax = plt.subplots(figsize=(7, 7))
    anim = meca.animate(ax, force_simulate=True)
    plt.show() 

    # 3. N'importe quelle fonction Python libre (dérivées calculées automatiquement)
    m3 = MotorRotatif2D(
        manivelle,
        law=lambda t: 0.5 * t**2 + 0.2 * np.sin(3 * t),
    )
    meca.motors = [m3]

    _, ax = plt.subplots(figsize=(7, 7))
    anim = meca.animate(ax, force_simulate=True)
    plt.show() 

if __name__ == "__main__":

    #exemple_bielle_manivelle(save=False)
    # exemple_stephenIII(save=True, bloc=True, interval=True)
    #animate_from_json(PATH_STEPHEN_III, bloc= True)
    #exemple_show_kinematics_trajectory()
    exemple_export_csv()
    #exemple_with_simulate()
    #exemple_with_label_vector()
    #exemple_show_one_frame()
    #exemple_motors()
    
