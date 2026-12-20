"""Verified bibliographic database, dynamic citation numbering, and BibTeX export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Citation:
    """Single verified bibliographic record with BibTeX metadata."""

    key: str
    entry_type: str
    bibtex_key: str
    authors: str
    bib_authors: str
    title: str
    venue: str
    year: int
    volume: str = ""
    issue: str = ""
    pages: str = ""
    doi: str = ""
    url: str = ""
    publisher: str = ""
    author_orcid: str = ""

    def format_text(self) -> str:
        """Render clean Vancouver/ACS-style citation text."""
        venue_clean = self.venue.rstrip(".")
        parts = [f"{self.authors}. {self.title}. {venue_clean}. {self.year}"]
        vol_str = ""
        if self.volume:
            vol_str = f";{self.volume}"
            if self.issue:
                vol_str += f"({self.issue})"
            if self.pages:
                vol_str += f":{self.pages}"
        elif self.pages:
            vol_str = f":{self.pages}"
        line = parts[0] + vol_str + "."
        if self.doi:
            line += f" doi:{self.doi}."
        elif self.url:
            line += f" {self.url}."
        return line

    def format_bibtex(self) -> str:
        """Render valid BibTeX entry for Zotero, EndNote, or LaTeX."""
        venue_field = (
            "booktitle"
            if self.entry_type == "inproceedings"
            else "howpublished"
            if self.entry_type == "misc"
            else "journal"
        )
        lines = [
            f"@{self.entry_type}{{{self.bibtex_key},",
            f"  author = {{{self.bib_authors}}},",
            f"  title = {{{{{self.title}}}}},",
            f"  {venue_field} = {{{self.venue}}},",
            f"  year = {{{self.year}}},",
        ]
        if self.volume:
            lines.append(f"  volume = {{{self.volume}}},")
        if self.issue:
            lines.append(f"  number = {{{self.issue}}},")
        if self.pages:
            lines.append(f"  pages = {{{self.pages}}},")
        if self.publisher:
            lines.append(f"  publisher = {{{self.publisher}}},")
        if self.doi:
            lines.append(f"  doi = {{{self.doi}}},")
        if self.url:
            lines.append(f"  url = {{{self.url}}},")
        lines.append("}")
        return "\n".join(lines)


AUTHOR_ORCID = "https://orcid.org/0009-0001-1389-9305"


CITATIONS: dict[str, Citation] = {
    "rxnforge": Citation(
        key="rxnforge",
        entry_type="misc",
        bibtex_key="taha2026rxnforge",
        authors="Taha MH",
        bib_authors="Taha, Moaz Hosny",
        title="RxnForge: A Synthesis-Aware, Multi-Engine De Novo Drug Design Workbench",
        venue="Faculty of Pharmacy, Sinai University (v1.0.1)",
        year=2026,
        publisher="Zenodo",
        doi="10.5281/zenodo.25418414",
        url="https://github.com/MoazHosnyTaha/RxnForge",
        author_orcid=AUTHOR_ORCID,
    ),
    "rxnflow": Citation(
        key="rxnflow",
        entry_type="inproceedings",
        bibtex_key="seo2025rxnflow",
        authors="Seo S, Kim M, Shen T, Ester M, Park J, Ahn S, Kim WY",
        bib_authors=(
            "Seo, Seonghwan and Kim, Minsu and Shen, Tony and Ester, Martin "
            "and Park, Jinkyoo and Ahn, Sungsoo and Kim, Woo Youn"
        ),
        title="Generative Flows on Synthetic Pathway for Drug Design",
        venue="Thirteenth International Conference on Learning Representations (ICLR)",
        year=2025,
        url="https://arxiv.org/abs/2410.04542",
    ),
    "unidock": Citation(
        key="unidock",
        entry_type="article",
        bibtex_key="yu2023unidock",
        authors="Yu Y, Cai C, Wang J, Bo Z, Zhu Z, Zheng H",
        bib_authors=(
            "Yu, Yuejiang and Cai, Chun and Wang, Jiayue and Bo, Zonghua "
            "and Zhu, Zhengdan and Zheng, Hang"
        ),
        title="Uni-Dock: GPU-Accelerated Docking Enables Ultralarge Virtual Screening",
        venue="J. Chem. Theory Comput.",
        year=2023,
        volume="19",
        issue="11",
        pages="3336-3345",
        doi="10.1021/acs.jctc.2c01145",
    ),
    "vina2010": Citation(
        key="vina2010",
        entry_type="article",
        bibtex_key="trott2010vina",
        authors="Trott O, Olson AJ",
        bib_authors="Trott, Oleg and Olson, Arthur J.",
        title=(
            "AutoDock Vina: improving the speed and accuracy of docking with a new "
            "scoring function, efficient optimization, and multithreading"
        ),
        venue="J. Comput. Chem.",
        year=2010,
        volume="31",
        issue="2",
        pages="455-461",
        doi="10.1002/jcc.21334",
    ),
    "vina2021": Citation(
        key="vina2021",
        entry_type="article",
        bibtex_key="eberhardt2021vina",
        authors="Eberhardt J, Santos-Martins D, Tillack AF, Forli S",
        bib_authors=(
            "Eberhardt, Jerome and Santos-Martins, Diogo and Tillack, Andreas F. "
            "and Forli, Stefano"
        ),
        title=(
            "AutoDock Vina 1.2.0: New Docking Methods, Expanded Force Field, "
            "and Python Bindings"
        ),
        venue="J. Chem. Inf. Model.",
        year=2021,
        volume="61",
        issue="8",
        pages="3891-3898",
        doi="10.1021/acs.jcim.1c00203",
    ),
    "vinardo": Citation(
        key="vinardo",
        entry_type="article",
        bibtex_key="quiroga2016vinardo",
        authors="Quiroga R, Villarreal MA",
        bib_authors="Quiroga, Rodrigo and Villarreal, Marcos A.",
        title=(
            "Vinardo: A Scoring Function Based on Autodock Vina Improves Scoring, "
            "Docking, and Virtual Screening"
        ),
        venue="PLoS ONE",
        year=2016,
        volume="11",
        issue="5",
        pages="e0155183",
        doi="10.1371/journal.pone.0155183",
    ),
    "autodock4": Citation(
        key="autodock4",
        entry_type="article",
        bibtex_key="morris2009autodock4",
        authors=(
            "Morris GM, Huey R, Lindstrom W, Sanner MF, Belew RK, Goodsell DS, Olson AJ"
        ),
        bib_authors=(
            "Morris, Garrett M. and Huey, Ruth and Lindstrom, William "
            "and Sanner, Michel F. and Belew, Richard K. and Goodsell, David S. "
            "and Olson, Arthur J."
        ),
        title=(
            "AutoDock4 and AutoDockTools4: Automated Docking with Selective "
            "Receptor Flexibility"
        ),
        venue="J. Comput. Chem.",
        year=2009,
        volume="30",
        issue="16",
        pages="2785-2791",
        doi="10.1002/jcc.21256",
    ),
    "plants": Citation(
        key="plants",
        entry_type="article",
        bibtex_key="korb2009plants",
        authors="Korb O, Stutzle T, Exner TE",
        bib_authors='Korb, Oliver and St{\\"u}tzle, Thomas and Exner, Thomas E.',
        title=(
            "Empirical Scoring Functions for Advanced Protein-Ligand Docking with PLANTS"
        ),
        venue="J. Chem. Inf. Model.",
        year=2009,
        volume="49",
        issue="1",
        pages="84-96",
        doi="10.1021/ci800298z",
    ),
    "openeye_fred": Citation(
        key="openeye_fred",
        entry_type="article",
        bibtex_key="mcgann2011fred",
        authors="McGann M",
        bib_authors="McGann, Mark",
        title="FRED Pose Prediction and Virtual Screening Accuracy",
        venue="J. Chem. Inf. Model.",
        year=2011,
        volume="51",
        issue="3",
        pages="578-596",
        doi="10.1021/ci100436p",
    ),
    "openeye_fred_2012": Citation(
        key="openeye_fred_2012",
        entry_type="article",
        bibtex_key="mcgann2012fred",
        authors="McGann M",
        bib_authors="McGann, Mark",
        title="FRED and HYBRID docking performance on standardized datasets",
        venue="J. Comput. Aided Mol. Des.",
        year=2012,
        volume="26",
        issue="8",
        pages="897-906",
        doi="10.1007/s10822-012-9584-8",
    ),
    "openeye_omega": Citation(
        key="openeye_omega",
        entry_type="article",
        bibtex_key="hawkins2010omega",
        authors="Hawkins PCD, Skillman AG, Warren GL, Ellingson BA, Stahl MT",
        bib_authors=(
            "Hawkins, Paul C. D. and Skillman, A. Geoffrey and Warren, Gregory L. "
            "and Ellingson, Benjamin A. and Stahl, Matthew T."
        ),
        title=(
            "Conformer Generation with OMEGA: Algorithm and Validation Using High "
            "Quality Structures from the Protein Databank and Cambridge Structural "
            "Database"
        ),
        venue="J. Chem. Inf. Model.",
        year=2010,
        volume="50",
        issue="4",
        pages="572-584",
        doi="10.1021/ci100031x",
    ),
    "gnina": Citation(
        key="gnina",
        entry_type="article",
        bibtex_key="mcnutt2025gnina13",
        authors="McNutt AT, Li Y, Meli R, Aggarwal R, Koes DR",
        bib_authors=(
            "McNutt, Andrew T. and Li, Yanjing and Meli, Rocco and Aggarwal, Rishal "
            "and Koes, David Ryan"
        ),
        title="GNINA 1.3: the next increment in molecular docking with deep learning",
        venue="J. Cheminform.",
        year=2025,
        volume="17",
        pages="28",
        doi="10.1186/s13321-025-00973-x",
    ),
    "posebusters": Citation(
        key="posebusters",
        entry_type="article",
        bibtex_key="buttenschoen2024posebusters",
        authors="Buttenschoen M, Morris GM, Deane CM",
        bib_authors=(
            "Buttenschoen, Martin and Morris, Garrett M. and Deane, Charlotte M."
        ),
        title=(
            "PoseBusters: AI-based docking methods fail to generate physically valid "
            "poses or generalise to novel sequences"
        ),
        venue="Chem. Sci.",
        year=2024,
        volume="15",
        issue="9",
        pages="3130-3139",
        doi="10.1039/D3SC04185A",
    ),
    "plip2025": Citation(
        key="plip2025",
        entry_type="article",
        bibtex_key="schake2025plip",
        authors="Schake P, Bolz SN, Linnemann K, Schroeder M",
        bib_authors=(
            "Schake, Philipp and Bolz, Sarah Naomi and Linnemann, Kai "
            "and Schroeder, Michael"
        ),
        title=(
            "PLIP 2025: introducing protein-protein interactions to the "
            "protein-ligand interaction profiler"
        ),
        venue="Nucleic Acids Res.",
        year=2025,
        volume="53",
        issue="W1",
        pages="W463-W465",
        doi="10.1093/nar/gkaf361",
    ),
    "plip2015": Citation(
        key="plip2015",
        entry_type="article",
        bibtex_key="salentin2015plip",
        authors="Salentin S, Schreiber S, Haupt VJ, Adasme MF, Schroeder M",
        bib_authors=(
            "Salentin, Sebastian and Schreiber, Sven and Haupt, V. Joachim "
            "and Adasme, Melissa F. and Schroeder, Michael"
        ),
        title="PLIP: fully automated protein-ligand interaction profiler",
        venue="Nucleic Acids Res.",
        year=2015,
        volume="43",
        issue="W1",
        pages="W443-W447",
        doi="10.1093/nar/gkv315",
    ),
    "prolif": Citation(
        key="prolif",
        entry_type="article",
        bibtex_key="bouysset2021prolif",
        authors="Bouysset C, Fiorucci S",
        bib_authors="Bouysset, Cedric and Fiorucci, Sebastien",
        title="ProLIF: a library to encode molecular interactions as fingerprints",
        venue="J. Cheminform.",
        year=2021,
        volume="13",
        pages="72",
        doi="10.1186/s13321-021-00548-6",
    ),
    "aizynthfinder": Citation(
        key="aizynthfinder",
        entry_type="article",
        bibtex_key="saigiridharan2024aizynthfinder",
        authors=(
            "Saigiridharan L, Hassen AK, Lai H, Torren-Peraire P, Engkvist O, Genheden S"
        ),
        bib_authors=(
            "Saigiridharan, Lakshidaa and Hassen, Alan Kai and Lai, Helen "
            "and Torren-Peraire, Paula and Engkvist, Ola and Genheden, Samuel"
        ),
        title=(
            "AiZynthFinder 4.0: developments based on learnings from 3 years "
            "of industrial application"
        ),
        venue="J. Cheminform.",
        year=2024,
        volume="16",
        issue="1",
        pages="57",
        doi="10.1186/s13321-024-00860-x",
    ),
    "rdkit": Citation(
        key="rdkit",
        entry_type="misc",
        bibtex_key="landrum_rdkit",
        authors="Landrum G, Tosco P, Kelley B, et al",
        bib_authors="Landrum, Greg and Tosco, Paolo and Kelley, Brian and others",
        title="RDKit: Open-Source Cheminformatics Software",
        venue="Zenodo",
        year=2025,
        url="https://www.rdkit.org",
    ),
    "meeko": Citation(
        key="meeko",
        entry_type="misc",
        bibtex_key="forlilab_meeko",
        authors="Santos-Martins D, Tillack AF, Forli S",
        bib_authors="Santos-Martins, Diogo and Tillack, Andreas F. and Forli, Stefano",
        title="Meeko: preparation of small molecules and receptors for AutoDock",
        venue="Forli Lab, Scripps Research",
        year=2025,
        url="https://github.com/forlilab/Meeko",
    ),
    "openbabel": Citation(
        key="openbabel",
        entry_type="article",
        bibtex_key="oboyle2011openbabel",
        authors="O'Boyle NM, Banck M, James CA, Morley C, Vandermeersch T, Hutchison GR",
        bib_authors=(
            "O'Boyle, Noel M. and Banck, Michael and James, Craig A. "
            "and Morley, Chris and Vandermeersch, Tim and Hutchison, Geoffrey R."
        ),
        title="Open Babel: An open chemical toolbox",
        venue="J. Cheminform.",
        year=2011,
        volume="3",
        pages="33",
        doi="10.1186/1758-2946-3-33",
    ),
    "pdbfixer": Citation(
        key="pdbfixer",
        entry_type="article",
        bibtex_key="eastman2024openmm",
        authors="Eastman P, Galvelis R, Peláez RP, et al",
        bib_authors=(
            "Eastman, Peter and Galvelis, Raimondas and Pelaez, Raul P. and others"
        ),
        title=(
            "OpenMM 8: Molecular Dynamics Simulation with Machine Learning Potentials "
            "(and PDBFixer)"
        ),
        venue="J. Phys. Chem. B",
        year=2024,
        volume="128",
        issue="1",
        pages="109-116",
        doi="10.1021/acs.jpcb.3c06662",
    ),
    "spyrmsd": Citation(
        key="spyrmsd",
        entry_type="article",
        bibtex_key="meli2020spyrmsd",
        authors="Meli R, Biggin PC",
        bib_authors="Meli, Rocco and Biggin, Philip C.",
        title="spyrmsd: symmetry-corrected RMSD calculations in Python",
        venue="J. Cheminform.",
        year=2020,
        volume="12",
        pages="49",
        doi="10.1186/s13321-020-00455-2",
    ),
    "rcsb_pdb": Citation(
        key="rcsb_pdb",
        entry_type="article",
        bibtex_key="berman2000pdb",
        authors="Berman HM, Westbrook J, Feng Z, et al",
        bib_authors="Berman, Helen M. and Westbrook, John and Feng, Zukang and others",
        title="The Protein Data Bank",
        venue="Nucleic Acids Res.",
        year=2000,
        volume="28",
        issue="1",
        pages="235-242",
        doi="10.1093/nar/28.1.235",
    ),
    "chembl": Citation(
        key="chembl",
        entry_type="article",
        bibtex_key="zdrazil2024chembl",
        authors="Zdrazil B, Felix E, Hunter F, et al",
        bib_authors="Zdrazil, Barbara and Felix, Eloy and Hunter, Fiona and others",
        title=(
            "The ChEMBL Database in 2023: a drug discovery platform spanning "
            "multiple bioactivity data types and time periods"
        ),
        venue="Nucleic Acids Res.",
        year=2024,
        volume="52",
        issue="D1",
        pages="D1180-D1192",
        doi="10.1093/nar/gkad1004",
    ),
    "qed": Citation(
        key="qed",
        entry_type="article",
        bibtex_key="bickerton2012qed",
        authors="Bickerton GR, Paolini GV, Besnard J, Muresan S, Hopkins AL",
        bib_authors=(
            "Bickerton, G. Richard and Paolini, Gaia V. and Besnard, Jeremy "
            "and Muresan, Sorel and Hopkins, Andrew L."
        ),
        title="Quantifying the chemical beauty of drugs",
        venue="Nat. Chem.",
        year=2012,
        volume="4",
        issue="2",
        pages="90-98",
        doi="10.1038/nchem.1243",
    ),
    "pains": Citation(
        key="pains",
        entry_type="article",
        bibtex_key="baell2010pains",
        authors="Baell JB, Holloway GA",
        bib_authors="Baell, Jonathan B. and Holloway, Georgina A.",
        title=(
            "New Substructure Filters for Removal of Pan Assay Interference "
            "Compounds (PAINS) from Screening Libraries and for Their Exclusion "
            "in Bioassays"
        ),
        venue="J. Med. Chem.",
        year=2010,
        volume="53",
        issue="7",
        pages="2719-2740",
        doi="10.1021/jm901137j",
    ),
    "brenk": Citation(
        key="brenk",
        entry_type="article",
        bibtex_key="brenk2008filters",
        authors="Brenk R, Schipani A, James D, et al",
        bib_authors=(
            "Brenk, Ruth and Schipani, Alessandro and James, Daniel "
            "and Krasowski, Agata and Gilbert, Ian H. and Frearson, Julie "
            "and Wyatt, Paul G."
        ),
        title=(
            "Lessons learnt from assembling screening libraries for drug "
            "discovery for neglected diseases"
        ),
        venue="ChemMedChem",
        year=2008,
        volume="3",
        issue="3",
        pages="435-444",
        doi="10.1002/cmdc.200700139",
    ),
    "lipinski": Citation(
        key="lipinski",
        entry_type="article",
        bibtex_key="lipinski2001ro5",
        authors="Lipinski CA, Lombardo F, Dominy BW, Feeney PJ",
        bib_authors=(
            "Lipinski, Christopher A. and Lombardo, Franco and Dominy, Beryl W. "
            "and Feeney, Paul J."
        ),
        title=(
            "Experimental and computational approaches to estimate solubility "
            "and permeability in drug discovery and development settings"
        ),
        venue="Adv. Drug Deliv. Rev.",
        year=2001,
        volume="46",
        issue="1-3",
        pages="3-26",
        doi="10.1016/S0169-409X(00)00129-0",
    ),
    "veber": Citation(
        key="veber",
        entry_type="article",
        bibtex_key="veber2002bioavailability",
        authors="Veber DF, Johnson SR, Cheng HY, Smith BR, Ward KW, Kopple KD",
        bib_authors=(
            "Veber, Daniel F. and Johnson, Stephen R. and Cheng, Hung-Yuan "
            "and Smith, Brian R. and Ward, Keith W. and Kopple, Kenneth D."
        ),
        title=(
            "Molecular properties that influence the oral bioavailability of "
            "drug candidates"
        ),
        venue="J. Med. Chem.",
        year=2002,
        volume="45",
        issue="12",
        pages="2615-2623",
        doi="10.1021/jm020017n",
    ),
    "butina": Citation(
        key="butina",
        entry_type="article",
        bibtex_key="butina1999clustering",
        authors="Butina D",
        bib_authors="Butina, Darko",
        title=(
            "Unsupervised data base clustering based on daylight's fingerprint "
            "and Tanimoto similarity: a fast and automated way to cluster small "
            "and large data sets"
        ),
        venue="J. Chem. Inf. Comput. Sci.",
        year=1999,
        volume="39",
        issue="4",
        pages="747-750",
        doi="10.1021/ci9803381",
    ),
    "sa_score": Citation(
        key="sa_score",
        entry_type="article",
        bibtex_key="ertl2009sascore",
        authors="Ertl P, Schuffenhauer A",
        bib_authors="Ertl, Peter and Schuffenhauer, Ansgar",
        title=(
            "Estimation of synthetic accessibility score of drug-like molecules "
            "based on molecular complexity and fragment contributions"
        ),
        venue="J. Cheminform.",
        year=2009,
        volume="1",
        pages="8",
        doi="10.1186/1758-2946-1-8",
    ),
    "esol": Citation(
        key="esol",
        entry_type="article",
        bibtex_key="delaney2004esol",
        authors="Delaney JS",
        bib_authors="Delaney, John S.",
        title="ESOL: Estimating Aqueous Solubility Directly from Molecular Structure",
        venue="J. Chem. Inf. Comput. Sci.",
        year=2004,
        volume="44",
        issue="3",
        pages="1000-1005",
        doi="10.1021/ci034243x",
    ),
    "boiled_egg": Citation(
        key="boiled_egg",
        entry_type="article",
        bibtex_key="daina2016boiledegg",
        authors="Daina A, Zoete V",
        bib_authors="Daina, Antoine and Zoete, Vincent",
        title=(
            "A BOILED-Egg To Predict Gastrointestinal Absorption and Brain "
            "Penetration of Small Molecules"
        ),
        venue="ChemMedChem",
        year=2016,
        volume="11",
        issue="11",
        pages="1117-1121",
        doi="10.1002/cmdc.201600182",
    ),
    "3dmol": Citation(
        key="3dmol",
        entry_type="article",
        bibtex_key="rego2015_3dmol",
        authors="Rego N, Koes D",
        bib_authors="Rego, Nicholas and Koes, David",
        title="3Dmol.js: molecular visualization with WebGL",
        venue="Bioinformatics",
        year=2015,
        volume="31",
        issue="8",
        pages="1322-1324",
        doi="10.1093/bioinformatics/btu829",
    ),
    "pymol": Citation(
        key="pymol",
        entry_type="misc",
        bibtex_key="pymol_schrodinger",
        authors="Schrödinger, LLC",
        bib_authors='{Schr{\\"o}dinger, LLC}',
        title="The PyMOL Molecular Graphics System, Version 3.1",
        venue="Schrödinger, LLC",
        year=2025,
        url="https://pymol.org",
    ),
}


def _collapse_numbers(nums: list[int]) -> str:
    """Format sorted unique citation integers like ``[1,2,3,5]`` -> ``[1–3,5]``."""
    unique = sorted(set(nums))
    ranges: list[str] = []
    i = 0
    while i < len(unique):
        start = unique[i]
        end = start
        while i + 1 < len(unique) and unique[i + 1] == end + 1:
            i += 1
            end = unique[i]
        if end - start >= 2:
            ranges.append(f"{start}–{end}")
        elif end > start:
            ranges.append(f"{start},{end}")
        else:
            ranges.append(str(start))
        i += 1
    return "[" + ",".join(ranges) + "]"


class CitationManager:
    """Tracks only cited references, numbered strictly by order of first appearance."""

    def __init__(self, catalog: dict[str, Citation] | None = None) -> None:
        self._catalog = catalog or CITATIONS
        self._order: list[str] = []
        self._numbers: dict[str, int] = {}

    def cite(self, *keys: str) -> str:
        """Register one or more citation keys and return formatted inline marker."""
        nums: list[int] = []
        for k in keys:
            if k not in self._catalog:
                raise KeyError(f"Unknown citation key: {k!r}")
            if k not in self._numbers:
                self._order.append(k)
                self._numbers[k] = len(self._order)
            nums.append(self._numbers[k])
        return _collapse_numbers(nums)

    @property
    def cited_keys(self) -> list[str]:
        return list(self._order)

    def render_numbered_references(self) -> list[tuple[int, str]]:
        return [(self._numbers[k], self._catalog[k].format_text()) for k in self._order]

    def render_bibtex(self) -> str:
        entries = [self._catalog[k].format_bibtex() for k in self._order]
        return "\n\n".join(entries) + ("\n" if entries else "")

    def export_bibtex(self, out_path: str | Path) -> Path:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.render_bibtex(), encoding="utf-8")
        return dest
