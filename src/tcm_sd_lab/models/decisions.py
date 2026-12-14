"""Class-aligned probabilities, ranking and split-conformal prediction sets."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from tcm_sd_lab.evaluation.metrics import score_matrix
from tcm_sd_lab.uncertainty.calibration import TemperatureScaler
from tcm_sd_lab.uncertainty.conformal import SplitConformal
from tcm_sd_lab.uncertainty.entropy import predictive_entropy


def label_hash(labels):
    return hashlib.sha256(json.dumps(list(labels),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


@dataclass(frozen=True)
class DecisionPipeline:
    labels: tuple[str,...]
    scaler: TemperatureScaler
    conformal: SplitConformal

    def __post_init__(self):
        if len(self.labels)<2 or len(set(self.labels))!=len(self.labels) or any(not isinstance(s,str) or not s for s in self.labels):
            raise ValueError('Expected a unique nonempty class coordinate system')

    @classmethod
    def fit(cls,labels,temp_scores,temp_y,conformal_scores,conformal_y,alpha=.1):
        a,b=score_matrix(temp_scores),score_matrix(conformal_scores)
        if a.shape[1]!=len(labels) or b.shape[1]!=len(labels): raise ValueError('Class coordinate mismatch')
        scaler=TemperatureScaler.fit(a,temp_y)
        conformal=SplitConformal.fit(scaler.predict(b),conformal_y,alpha=alpha)
        return cls(tuple(labels),scaler,conformal)

    def predict(self,scores):
        scores=score_matrix(scores)
        if scores.shape[1]!=len(self.labels): raise ValueError('Class coordinate mismatch')
        probs=self.scaler.predict(scores)
        member=self.conformal.predict(probs)
        return {'probabilities':probs,'order':np.argsort(-scores,axis=1,kind='stable'),
                'member':member,'entropy':predictive_entropy(probs),
                'max_probability':probs.max(axis=1),'needs_review':member.sum(axis=1)!=1}

    def to_dict(self):
        return {'schema_version':1,'labels':list(self.labels),'label_sha256':label_hash(self.labels),
                'temperature':self.scaler.to_dict(),'conformal':self.conformal.to_dict(),
                'review_policy':'prediction_set_size_is_not_one',
                'scope':'single_reference_closed_set; review flag is not an OOD detector'}

    @classmethod
    def from_dict(cls,data):
        labels=tuple(data['labels'])
        if data['schema_version']!=1 or label_hash(labels)!=data['label_sha256']:
            raise ValueError('Label map or schema mismatch')
        c=data['conformal']
        threshold=float('inf') if c['threshold_is_infinite'] else float(c['threshold'])
        if not 0<c['alpha']<1 or c['n_calibration']<1 or c['order_statistic_rank']<1 or np.isnan(threshold):
            raise ValueError('Invalid conformal state')
        return cls(labels,TemperatureScaler.from_dict(data['temperature']),
                   SplitConformal(c['alpha'],c['order_statistic_rank'],c['n_calibration'],threshold))
