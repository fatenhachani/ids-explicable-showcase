"""Lire une vraie capture réseau (.pcap / .pcapng) et la découper en flux.

Le modèle n'a jamais vu de paquets : il a appris sur des FLUX (une conversation
entre deux machines) décrits par 69 mesures, calculées par l'outil CICFlowMeter
(version de 2017, écrite en Java). Pour analyser une capture, il faut donc refaire
exactement le même travail que CICFlowMeter, sinon le modèle serait perdu.

Ce module est une réécriture en Python de cet outil, faite en lisant son code
source (dépôt github.com/ahlashkari/CICFlowMeter, fichiers BasicFlow.java,
FlowGenerator.java et PacketReader.java de février 2018, la plus ancienne version
publiée). On reproduit aussi, VOLONTAIREMENT, ses défauts, car le modèle les a
appris (voir docs/pcap_explication.md) :

  1. les 8 colonnes « ... Flag Count » ne regardent que le PREMIER paquet du flux,
     et sont mélangées (la colonne « PSH Flag Count » contient en réalité le SYN...) ;
  2. pour un paquet UDP, la « taille d'en-tête » est celle du DERNIER paquet TCP lu ;
  3. la taille des données inclut les octets de bourrage Ethernet (un paquet
     de 54 octets est complété à 60, d'où 6 octets « de données ») ;
  4. le premier paquet est compté deux fois dans les statistiques de taille ;
  5. un paquet FIN ferme le flux tout de suite (la fin de la conversation crée
     de petits flux séparés) ;
  6. « Init_Win_bytes_backward » est la fenêtre du DERNIER paquet retour.

Utilisation :
    from pcap_flows import pcap_to_flows
    flux = pcap_to_flows("capture.pcap")       # DataFrame : 1 ligne = 1 flux

En ligne de commande (remplace CICFlowMeter) :
    python src/pcap_flows.py capture.pcap -o flux.csv
"""
from __future__ import annotations

import argparse
import io
import socket
import struct
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

FLOW_TIMEOUT = 120_000_000      # µs : un flux dure au plus 120 s (valeur de CIC-IDS2017)
ACTIVITY_TIMEOUT = 5_000_000    # µs : 5 s de silence = une pause (« Idle »)

# Bits du champ « flags » de l'en-tête TCP.
FIN, SYN, RST, PSH, ACK, URG, ECE, CWR = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80

# CICFlowMeter range les compteurs de drapeaux dans une HashMap Java, puis les écrit
# dans l'ordre de la HashMap (RST, PSH, ECE, SYN, ACK, FIN, URG, CWR) sous des
# colonnes nommées dans un autre ordre. Résultat : chaque colonne contient un autre
# drapeau que son nom. On garde ce mélange, car le modèle a appris avec.
FLAG_COLUMNS = {                 # nom de la colonne -> drapeau réellement mesuré
    "FIN Flag Count": RST,
    "SYN Flag Count": PSH,
    "RST Flag Count": ECE,
    "PSH Flag Count": SYN,
    "ACK Flag Count": ACK,
    "URG Flag Count": FIN,
    "CWE Flag Count": URG,
    "ECE Flag Count": CWR,
}

ID_COLUMNS = ["Flow ID", "Source IP", "Source Port", "Destination IP",
              "Protocol", "Timestamp"]


@dataclass
class Packet:
    ts: int            # instant d'arrivée, en microsecondes
    src: bytes         # adresse IP source (4 octets)
    dst: bytes
    sport: int
    dport: int
    proto: int         # 6 = TCP, 17 = UDP, 0 = autre (ICMP...)
    payload: int       # octets de données (après l'en-tête TCP/UDP)
    header: int        # taille de l'en-tête TCP (ou UDP, voir défaut n° 2)
    window: int = -1   # fenêtre TCP (-1 si UDP)
    flags: int = 0     # drapeaux TCP

    def flow_id(self) -> str:
        """Même identifiant dans les deux sens de la conversation.
        CICFlowMeter compare les adresses octet par octet, en octets SIGNÉS (Java)."""
        forward = True
        for a, b in zip(self.src, self.dst):
            if a != b:
                sa, sb = (a - 256 if a > 127 else a), (b - 256 if b > 127 else b)
                forward = sa < sb
                break
        s, d = socket.inet_ntoa(self.src), socket.inet_ntoa(self.dst)
        if forward:
            return f"{s}-{d}-{self.sport}-{self.dport}-{self.proto}"
        return f"{d}-{s}-{self.dport}-{self.sport}-{self.proto}"


# ----------------------------------------------------------------------------- lecture

def _ip_offset(linktype: int, buf: bytes) -> int | None:
    """Position du début de l'en-tête IPv4 dans la trame, selon le type de lien."""
    if linktype == 1:                                     # Ethernet
        off, etype = 14, struct.unpack_from("!H", buf, 12)[0]
        while etype in (0x8100, 0x88A8):                  # étiquettes VLAN
            etype = struct.unpack_from("!H", buf, off + 2)[0]
            off += 4
        return off if etype == 0x0800 else None
    if linktype == 113:                                   # Linux « cooked » (any)
        return 16 if struct.unpack_from("!H", buf, 14)[0] == 0x0800 else None
    if linktype == 276:                                   # Linux cooked v2
        return 20 if struct.unpack_from("!H", buf, 0)[0] == 0x0800 else None
    if linktype in (0, 108):                              # boucle locale BSD
        return 4 if buf[0] in (2, 0) and buf[3] in (2, 0) else None
    if linktype in (12, 14, 101, 228):                    # IP brut
        return 0 if buf[0] >> 4 == 4 else None
    return None


class _Reader:
    """Transforme les trames en Packet. Garde en mémoire la taille du dernier en-tête
    TCP, pour reproduire le défaut n° 2 (UDP)."""

    def __init__(self):
        self.last_tcp_header = 0
        self.skipped = 0          # trames non IPv4 (ARP, IPv6...)

    def parse(self, linktype: int, ts: int, buf: bytes) -> Packet | None:
        try:
            off = _ip_offset(linktype, buf)
            if off is None or buf[off] >> 4 != 4:
                self.skipped += 1
                return None
            ihl = (buf[off] & 0x0F) * 4
            proto = buf[off + 9]
            frag = struct.unpack_from("!H", buf, off + 6)[0] & 0x1FFF
            src, dst = bytes(buf[off + 12:off + 16]), bytes(buf[off + 16:off + 20])
            t = off + ihl
            if proto == 6 and frag == 0:
                sport, dport = struct.unpack_from("!HH", buf, t)
                hlen = (buf[t + 12] >> 4) * 4
                flags = buf[t + 13]
                window = struct.unpack_from("!H", buf, t + 14)[0]
                self.last_tcp_header = hlen
                return Packet(ts, src, dst, sport, dport, 6,
                              max(len(buf) - t - hlen, 0), hlen, window, flags)
            if proto == 17 and frag == 0:
                sport, dport = struct.unpack_from("!HH", buf, t)
                return Packet(ts, src, dst, sport, dport, 17,
                              max(len(buf) - t - 8, 0), self.last_tcp_header)
            # Autre protocole (ICMP...) : CICFlowMeter crée quand même un paquet,
            # sans ports ni données.
            return Packet(ts, src, dst, 0, 0, 0, 0, 0)
        except (IndexError, struct.error):
            self.skipped += 1
            return None


def read_packets(source):
    """Lit un fichier .pcap ou .pcapng (chemin, octets ou fichier ouvert).
    Renvoie (liste de Packet, nombre de trames ignorées)."""
    import dpkt

    if isinstance(source, (bytes, bytearray)):
        f = io.BytesIO(source)
    elif isinstance(source, (str, Path)):
        f = open(source, "rb")
    else:
        f = source
    try:
        try:
            pcap = dpkt.pcap.UniversalReader(f)
        except (ValueError, dpkt.dpkt.NeedData) as e:
            raise ValueError("Ce fichier n'est pas une capture .pcap ou .pcapng lisible.") from e
        linktype = pcap.datalink()
        reader = _Reader()
        packets = []
        for ts, buf in pcap:
            p = reader.parse(linktype, int(round(float(ts) * 1_000_000)), buf)
            if p is not None:
                packets.append(p)
        return packets, reader.skipped
    finally:
        if isinstance(source, (str, Path)):
            f.close()


# ----------------------------------------------------------------------------- flux

def _stats(values):
    """max, min, moyenne, écart-type comme Apache SummaryStatistics (écart-type
    « corrigé », divisé par n-1 ; 0 s'il n'y a qu'une valeur)."""
    a = np.asarray(values, dtype=float)
    if not len(a):                  # capture vide : aucune valeur à résumer
        return 0.0, 0.0, 0.0, 0.0
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return float(a.max()), float(a.min()), float(a.mean()), std


@dataclass
class Flow:
    first: Packet
    src: bytes = b""
    dst: bytes = b""
    sport: int = 0
    dport: int = 0
    fwd: list = field(default_factory=list)       # tailles des données, sens aller
    bwd: list = field(default_factory=list)       # sens retour
    lengths: list = field(default_factory=list)   # toutes les tailles (1er paquet 2 fois)
    flow_iat: list = field(default_factory=list)
    fwd_iat: list = field(default_factory=list)
    bwd_iat: list = field(default_factory=list)
    active: list = field(default_factory=list)
    idle: list = field(default_factory=list)

    def __post_init__(self):
        p = self.first
        self.src, self.dst, self.sport, self.dport = p.src, p.dst, p.sport, p.dport
        self.proto = p.proto
        self.start = self.last_seen = self.fwd_last = self.bwd_last = p.ts
        self.start_active = self.end_active = p.ts
        self.lengths += [p.payload, p.payload]        # défaut n° 4
        self.fwd.append(p.payload)
        self.fwd_header, self.bwd_header = p.header, 0
        self.min_seg = p.header
        self.init_win_fwd, self.init_win_bwd = p.window, -1
        self.first_flags = p.flags                    # défaut n° 1
        self.act_data_fwd = 0                         # le 1er paquet n'est pas compté

    def count(self) -> int:
        return len(self.fwd) + len(self.bwd)

    def update_active_idle(self, now: int, threshold: int = ACTIVITY_TIMEOUT):
        if now - self.end_active > threshold:
            if self.end_active - self.start_active > 0:
                self.active.append(self.end_active - self.start_active)
            self.idle.append(now - self.end_active)
            self.start_active = self.end_active = now
        else:
            self.end_active = now

    def add(self, p: Packet):
        self.lengths.append(p.payload)
        if p.src == self.src:                         # même IP source = sens aller
            if p.payload >= 1:
                self.act_data_fwd += 1
            self.fwd.append(p.payload)
            self.fwd_header += p.header
            if len(self.fwd) > 1:
                self.fwd_iat.append(p.ts - self.fwd_last)
            self.fwd_last = p.ts
            self.min_seg = min(self.min_seg, p.header)
        else:
            self.bwd.append(p.payload)
            self.init_win_bwd = p.window              # défaut n° 6
            self.bwd_header += p.header
            if len(self.bwd) > 1:
                self.bwd_iat.append(p.ts - self.bwd_last)
            self.bwd_last = p.ts
        self.flow_iat.append(p.ts - self.last_seen)
        self.last_seen = p.ts

    def features(self) -> dict:
        """Les mesures, avec les noms de colonnes de CIC-IDS2017."""
        dur = self.last_seen - self.start
        nf, nb, n = len(self.fwd), len(self.bwd), self.count()
        bf, bb = sum(self.fwd), sum(self.bwd)
        with np.errstate(divide="ignore", invalid="ignore"):   # durée 0 -> infini, comme Java
            per_s = np.float64(dur) / 1e6
            flow_bytes = float(np.float64(bf + bb) / per_s)
            flow_pkts = float(np.float64(n) / per_s)
        fmax, fmin, fmean, fstd = _stats(self.fwd)
        bmax, bmin, bmean, bstd = _stats(self.bwd) if nb else (0, 0, 0, 0)
        imax, imin, imean, istd = _stats(self.flow_iat)
        fi = _stats(self.fwd_iat) if nf > 1 else (0, 0, 0, 0)
        bi = _stats(self.bwd_iat) if nb > 1 else (0, 0, 0, 0)
        lmax, lmin, lmean, lstd = _stats(self.lengths)
        ac = _stats(self.active) if self.active else (0, 0, 0, 0)
        idl = _stats(self.idle) if self.idle else (0, 0, 0, 0)
        f = {
            "Destination Port": self.dport,
            "Flow Duration": dur,
            "Total Fwd Packets": nf,
            "Total Backward Packets": nb,
            "Total Length of Fwd Packets": bf,
            "Total Length of Bwd Packets": bb,
            "Fwd Packet Length Max": fmax,
            "Fwd Packet Length Min": fmin,
            "Fwd Packet Length Mean": fmean,
            "Fwd Packet Length Std": fstd,
            "Bwd Packet Length Max": bmax,
            "Bwd Packet Length Min": bmin,
            "Bwd Packet Length Mean": bmean,
            "Bwd Packet Length Std": bstd,
            "Flow Bytes/s": flow_bytes,
            "Flow Packets/s": flow_pkts,
            "Flow IAT Mean": imean,
            "Flow IAT Std": istd,
            "Flow IAT Max": imax,
            "Flow IAT Min": imin,
            "Fwd IAT Total": sum(self.fwd_iat) if nf > 1 else 0,
            "Fwd IAT Mean": fi[2],
            "Fwd IAT Std": fi[3],
            "Fwd IAT Max": fi[0],
            "Fwd IAT Min": fi[1],
            "Bwd IAT Total": sum(self.bwd_iat) if nb > 1 else 0,
            "Bwd IAT Mean": bi[2],
            "Bwd IAT Std": bi[3],
            "Bwd IAT Max": bi[0],
            "Bwd IAT Min": bi[1],
            "Fwd PSH Flags": int(bool(self.first_flags & PSH)),
            "Fwd URG Flags": int(bool(self.first_flags & URG)),
            "Fwd Header Length": self.fwd_header,
            "Bwd Header Length": self.bwd_header,
            "Fwd Packets/s": nf / (dur / 1e6) if dur > 0 else 0.0,
            "Bwd Packets/s": nb / (dur / 1e6) if dur > 0 else 0.0,
            "Min Packet Length": lmin,
            "Max Packet Length": lmax,
            "Packet Length Mean": lmean,
            "Packet Length Std": lstd,
            "Packet Length Variance": lstd ** 2,
        }
        for col, bit in FLAG_COLUMNS.items():
            f[col] = int(bool(self.first_flags & bit))
        f.update({
            "Down/Up Ratio": nb // nf if nf else 0,
            "Average Packet Size": sum(self.lengths) / n,
            "Avg Fwd Segment Size": bf / nf if nf else 0.0,
            "Avg Bwd Segment Size": bb / nb if nb else 0.0,
            "Subflow Fwd Packets": nf,       # un seul « sous-flux » dans la version 2017
            "Subflow Fwd Bytes": bf,
            "Subflow Bwd Packets": nb,
            "Subflow Bwd Bytes": bb,
            "Init_Win_bytes_forward": self.init_win_fwd,
            "Init_Win_bytes_backward": self.init_win_bwd,
            "act_data_pkt_fwd": self.act_data_fwd,
            "min_seg_size_forward": self.min_seg,
            "Active Mean": ac[2], "Active Std": ac[3], "Active Max": ac[0], "Active Min": ac[1],
            "Idle Mean": idl[2], "Idle Std": idl[3], "Idle Max": idl[0], "Idle Min": idl[1],
        })
        return f

    def identity(self) -> dict:
        return {
            "Flow ID": self.first.flow_id(),
            "Source IP": socket.inet_ntoa(self.src),
            "Source Port": self.sport,
            "Destination IP": socket.inet_ntoa(self.dst),
            "Protocol": self.proto,
            "Timestamp": datetime.fromtimestamp(self.start / 1e6, tz=timezone.utc)
                                 .strftime("%Y-%m-%d %H:%M:%S.%f"),
        }


def packets_to_flows(packets, flow_timeout=FLOW_TIMEOUT, activity_timeout=ACTIVITY_TIMEOUT):
    """Regroupe les paquets en flux, avec les règles de FlowGenerator.java.
    Les flux d'un seul paquet sont jetés (CICFlowMeter ne les écrit pas)."""
    current: dict[str, Flow] = {}
    done: list[Flow] = []
    for p in sorted(packets, key=lambda q: q.ts):
        key = p.flow_id()
        flow = current.get(key)
        if flow is None:
            current[key] = Flow(p)
        elif p.ts - flow.start > flow_timeout:        # trop long : on coupe
            if flow.count() > 1:
                done.append(flow)
            new = Flow(p)
            # Le nouveau flux garde le sens de l'ancien (comme dans le code Java).
            new.src, new.dst, new.sport, new.dport = flow.src, flow.dst, flow.sport, flow.dport
            current[key] = new
        elif p.flags & FIN:                           # défaut n° 5
            flow.add(p)
            done.append(flow)
            del current[key]
        else:
            flow.update_active_idle(p.ts, activity_timeout)
            flow.add(p)
    done += [f for f in current.values() if f.count() > 1]
    done.sort(key=lambda f: f.start)
    return done


def pcap_to_flows(source) -> pd.DataFrame:
    """Capture -> tableau de flux au format CIC-IDS2017 (colonnes d'identité en plus).
    L'attribut .attrs contient quelques chiffres sur la lecture."""
    packets, skipped = read_packets(source)
    flows = packets_to_flows(packets)
    df = pd.DataFrame([{**f.identity(), **f.features()} for f in flows])
    if df.empty:
        df = pd.DataFrame(columns=ID_COLUMNS + list(Flow(_DUMMY).features()))
    df.attrs.update(paquets=len(packets), trames_ignorees=skipped, flux=len(df))
    return df


_DUMMY = Packet(0, b"\0\0\0\0", b"\0\0\0\0", 0, 0, 0, 0, 0)


def is_capture(name: str) -> bool:
    return Path(name).suffix.lower() in (".pcap", ".pcapng", ".cap")


def main():
    ap = argparse.ArgumentParser(description="Convertit une capture .pcap en flux CIC-IDS2017.")
    ap.add_argument("capture")
    ap.add_argument("-o", "--sortie", help="fichier CSV de sortie (défaut : <capture>.csv)")
    args = ap.parse_args()
    df = pcap_to_flows(args.capture)
    out = args.sortie or str(Path(args.capture).with_suffix(".csv"))
    df.to_csv(out, index=False)
    print(f"{df.attrs['paquets']} paquets IPv4 lus, {df.attrs['trames_ignorees']} trames "
          f"ignorées (non IPv4), {len(df)} flux écrits dans {out}")


if __name__ == "__main__":
    main()
