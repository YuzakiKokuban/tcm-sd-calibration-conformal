from pathlib import Path
import tempfile
import unittest

from tcm_sd_lab.models.qwen_classifier import pool_last_valid
from tcm_sd_lab.training.full_support import (
    epoch_batches,lr_factor,atomic_json,read_json,save_checkpoint,load_checkpoint,RunLock,
    collate_encoded,backward_optimizer_batch,resolve_runtime_options,verify_runtime_kernel,
    check_runtime_policy,record_launch,
)


class FullTrainingTests(unittest.TestCase):
    def test_fla_micro1_preserves_single_record_scoring(self):
        from types import SimpleNamespace
        runtime=resolve_runtime_options(SimpleNamespace(runtime_profile='fla-micro1'),required_profile='fla-micro1')
        self.assertEqual(runtime['train_micro_batch'],1)
        self.assertEqual(runtime['score_batch_size'],1)
        self.assertEqual(runtime['kernel'],'fla')

    def test_supported_model_identity_requires_matching_config_and_snapshot(self):
        from tcm_sd_lab.training import full_support
        self.assertTrue(hasattr(full_support,'validate_model_identity'))
        validate=full_support.validate_model_identity
        for size in ('4B','9B'):
            model_id='Qwen/Qwen3.5-'+size
            self.assertEqual(validate({'model_path':'models/Qwen3.5-'+size},{'model_id':model_id}),model_id)
        with self.assertRaises(ValueError):
            validate({'model_path':'models/Qwen3.5-9B'},{'model_id':'Qwen/Qwen3.5-4B'})
        with self.assertRaises(ValueError):
            validate({'model_path':'models/other'},{'model_id':'Qwen/other'})

    def test_only_one_worker_can_hold_the_run_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'worker.lock'
            with RunLock(path):
                with self.assertRaises(RuntimeError):RunLock(path)
            with RunLock(path):pass

    def test_every_row_once_partial_batch_and_resume_cursor(self):
        batches=epoch_batches(19,8,42,0)
        self.assertEqual(sorted(sum(batches,[])),list(range(19)))
        self.assertEqual([len(b) for b in batches],[8,8,3])
        self.assertEqual(batches,epoch_batches(19,8,42,0))
        self.assertNotEqual(batches,epoch_batches(19,8,42,1))
        prefix=sum(batches[:2],[]);resumed=sum(epoch_batches(19,8,42,0)[2:],[])
        self.assertEqual(len(set(prefix)&set(resumed)),0)
        self.assertEqual(sorted(prefix+resumed),list(range(19)))

    def test_dynamic_right_padding_and_short_microbatch_objective(self):
        import torch
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.scale=torch.nn.Parameter(torch.tensor(.7))
            def forward(self,input_ids,attention_mask):
                feature=(input_ids*attention_mask).sum(dim=1,keepdim=True).float()
                return torch.cat((self.scale*feature,-self.scale*feature),dim=1)
        encoded=[{'input_ids':[1,2,3],'label':0},{'input_ids':[4],'label':1},{'input_ids':[2,5],'label':0}]
        batch=collate_encoded(encoded,pad_id=0,device='cpu')
        self.assertEqual(batch['input_ids'].tolist(),[[1,2,3],[4,0,0],[2,5,0]])
        self.assertEqual(batch['attention_mask'].tolist(),[[1,1,1],[1,0,0],[1,1,0]])
        expected=Tiny();expected_loss=torch.nn.functional.cross_entropy(expected(**batch),torch.tensor([0,1,0]));expected_loss.backward()
        for microbatch in (1,2,3):
            actual=Tiny()
            mean_loss=backward_optimizer_batch(actual,encoded,micro_batch_size=microbatch,pad_id=0,device='cpu')
            self.assertAlmostEqual(mean_loss,float(expected_loss.detach()),places=6)
            torch.testing.assert_close(actual.scale.grad,expected.scale.grad,rtol=1e-5,atol=1e-6)
        with self.assertRaises(ValueError):backward_optimizer_batch(Tiny(),encoded,micro_batch_size=0,pad_id=0,device='cpu')
        with self.assertRaises(ValueError):collate_encoded([],pad_id=0,device='cpu')

    def test_class_weights_use_train_counts_and_keep_sample_mean_one(self):
        import torch
        from tcm_sd_lab.training.full_support import training_class_weights
        y=[0]+[1]*4+[2]*16
        torch.testing.assert_close(training_class_weights(y,3,'capped_inverse_sqrt'),torch.tensor([3.,1.5,.75]))
        torch.testing.assert_close(training_class_weights(y,3,'cross_entropy'),torch.ones(3))
        torch.testing.assert_close(training_class_weights([0,1,2]*2,3,'capped_inverse_sqrt'),torch.ones(3))
        clipped=training_class_weights([0]+[1]*100+[2]*10000,3,'capped_inverse_sqrt')
        self.assertAlmostEqual(float(clipped.max()/clipped.min()),6.,places=5)
        self.assertAlmostEqual(float((clipped*torch.tensor([1,100,10000])).sum()/10101),1.,places=6)
        for labels,classes,policy in (([],2,'cross_entropy'),([0,0],2,'capped_inverse_sqrt'),
                ([0,2],2,'cross_entropy'),([0,-1],2,'cross_entropy'),([0.,1.],2,'cross_entropy'),
                ([0,1],2,'typo')):
            with self.subTest(labels=labels,policy=policy):
                with self.assertRaises(ValueError):training_class_weights(labels,classes,policy)

    def test_weighted_loss_and_gradients_match_full_batch_including_short_batch(self):
        import torch
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.scale=torch.nn.Parameter(torch.tensor(.07))
            def forward(self,input_ids,attention_mask):
                feature=(input_ids*attention_mask).sum(dim=1,keepdim=True).float()
                return torch.cat((self.scale*feature,-self.scale*feature),dim=1)
        encoded=[{'input_ids':[1,2,3],'label':0},{'input_ids':[4],'label':1},{'input_ids':[2,5],'label':0}]
        weights=torch.tensor([.5,3.])
        for records in (encoded,encoded[:1]):
            expected=Tiny();targets=torch.tensor([r['label'] for r in records])
            logits=expected(**collate_encoded(records,0,'cpu'))
            expected_loss=(torch.nn.functional.cross_entropy(logits,targets,reduction='none')*weights[targets]).mean()
            expected_loss.backward()
            for microbatch in (1,2,4):
                actual=Tiny()
                loss=backward_optimizer_batch(actual,records,microbatch,0,'cpu',class_weights=weights)
                self.assertAlmostEqual(loss,float(expected_loss.detach()),places=6)
                torch.testing.assert_close(actual.scale.grad,expected.scale.grad,rtol=1e-5,atol=1e-6)

    def test_initialization_fingerprint_tracks_only_trainable_parameters(self):
        import torch
        from tcm_sd_lab.training.full_support import trainable_parameter_hash
        model=torch.nn.Linear(2,2)
        model.bias.requires_grad_(False)
        first=trainable_parameter_hash(model)
        with torch.no_grad():model.bias.add_(1)
        self.assertEqual(first,trainable_parameter_hash(model))
        with torch.no_grad():model.weight[0,0].add_(1)
        self.assertNotEqual(first,trainable_parameter_hash(model))
        copy=torch.nn.Linear(2,2);copy.bias.requires_grad_(False);copy.load_state_dict(model.state_dict())
        self.assertEqual(trainable_parameter_hash(model),trainable_parameter_hash(copy))

    def test_pooling_uses_last_valid_token_not_nonzero_padding(self):
        import torch
        hidden=torch.tensor([[[1.],[2.],[90.],[90.]],[[3.],[4.],[5.],[90.]]])
        mask=torch.tensor([[1,1,0,0],[1,1,1,0]])
        torch.testing.assert_close(pool_last_valid(hidden,mask),torch.tensor([[2.],[5.]]))
        with self.assertRaises(ValueError):pool_last_valid(hidden,torch.tensor([[0,1,1,0],[1,1,1,0]]))
        with self.assertRaises(ValueError):pool_last_valid(hidden,torch.zeros_like(mask))

    def test_named_runtime_profiles_require_explicit_resume_choice(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        baseline=resolve_runtime_options(SimpleNamespace())
        self.assertEqual(baseline,{'profile':'baseline','train_micro_batch':1,'score_batch_size':1,'attention':'sdpa','gradient_checkpointing':True,'kernel':'pytorch'})
        selected=resolve_runtime_options(SimpleNamespace(resume=True,runtime_profile='fla-micro4'))
        self.assertEqual(selected['train_micro_batch'],4)
        self.assertEqual(selected['score_batch_size'],1)
        self.assertEqual(selected['kernel'],'fla')
        with self.assertRaises(ValueError):resolve_runtime_options(SimpleNamespace(resume=True))
        with self.assertRaises(ValueError):resolve_runtime_options(SimpleNamespace(runtime_profile='unknown'))
        with patch('tcm_sd_lab.training.full_support.sys.path',['F:/TCM-SD/experiments/kernel-probe/site']):
            with self.assertRaises(RuntimeError):verify_runtime_kernel(baseline)

    def test_experiment_required_runtime_rejects_default_and_wrong_profile(self):
        from types import SimpleNamespace
        for options in (SimpleNamespace(),SimpleNamespace(runtime_profile='baseline')):
            with self.assertRaises(ValueError):resolve_runtime_options(options,required_profile='fla-micro4')
        result=resolve_runtime_options(SimpleNamespace(runtime_profile='fla-micro4'),required_profile='fla-micro4')
        self.assertEqual(result['kernel'],'fla')
        self.assertEqual(result['train_micro_batch'],4)

    def test_runtime_policy_survives_resume_and_each_launch_records_source(self):
        from types import SimpleNamespace
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            initial=resolve_runtime_options(SimpleNamespace(runtime_profile='baseline'))
            resumed=resolve_runtime_options(SimpleNamespace(resume=True,runtime_profile='baseline'))
            check_runtime_policy(root/'runtime.json',initial)
            check_runtime_policy(root/'runtime.json',resumed)
            with self.assertRaises(ValueError):check_runtime_policy(root/'runtime.json',resolve_runtime_options(SimpleNamespace(resume=True,runtime_profile='fla-micro4')))
            first=record_launch(root,False,None)
            checkpoint=root/'checkpoints/step-00000001-test';checkpoint.mkdir(parents=True)
            (checkpoint/'metadata.json').write_text('{}',encoding='utf-8');(checkpoint/'training.pt').write_bytes(b'training')
            second=record_launch(root,True,'step-00000001-test')
            self.assertFalse(first['resumed']);self.assertTrue(second['resumed'])
            self.assertEqual(second['source_checkpoint'],'step-00000001-test')
            self.assertEqual(second['source_training_sha256'],hashlib.sha256(b'training').hexdigest())
            self.assertEqual(len(list((root/'launches').glob('*.json'))),2)

    def test_learning_rate_and_atomic_json(self):
        values=[lr_factor(i,4,20) for i in range(21)]
        self.assertTrue(all(0<=v<=1 for v in values))
        self.assertGreater(values[0],0)
        self.assertEqual(values[3],1)
        self.assertEqual(values[20],0)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'state.json';atomic_json(p,{'step':2})
            self.assertEqual(read_json(p),{'step':2})
            with self.assertRaises(ValueError):atomic_json(p,{'bad':float('nan')})
            self.assertEqual(read_json(p),{'step':2})

    def test_checkpoint_roundtrip_integrity_and_resume_identity(self):
        import torch
        class Model:
            def __init__(self):self.weight=torch.tensor([1.,2.])
            def save_weights(self,p):
                p.mkdir(parents=True,exist_ok=True);torch.save(self.weight,p/'weight.pt')
            def restore_weights(self,p):self.weight=torch.load(p/'weight.pt',weights_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m=Model()
            state={'epoch':0,'next_batch':2,'global_step':2,'samples_seen':16,'best_checkpoint':None}
            identity={'config_sha256':'A','label_sha256':'B','base_revision':'C'}
            saved=save_checkpoint(root,m,{'optimizer':{'v':torch.tensor([3.])}},state,identity,keep=2)
            m.weight.zero_()
            restored,extra=load_checkpoint(root,saved,m,identity)
            self.assertEqual(restored['samples_seen'],16)
            self.assertEqual(m.weight.tolist(),[1.,2.])
            self.assertEqual(extra['optimizer']['v'].tolist(),[3.])
            with self.assertRaises(ValueError):load_checkpoint(root,saved,m,{**identity,'label_sha256':'wrong'})
            (root/saved/'weights'/'weight.pt').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):load_checkpoint(root,saved,m,identity)

    def test_weighted_checkpoint_resume_matches_continuous_training(self):
        import torch
        from tcm_sd_lab.training.full_support import trainable_parameter_hash
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.layer=torch.nn.Linear(1,2);self.dropout=torch.nn.Dropout(.2)
            def forward(self,input_ids,attention_mask):
                feature=(input_ids*attention_mask).sum(dim=1,keepdim=True).float()
                return self.layer(self.dropout(feature))
            def save_weights(self,p):
                p.mkdir(parents=True);torch.save(self.state_dict(),p/'weights.pt')
            def restore_weights(self,p):self.load_state_dict(torch.load(p/'weights.pt',weights_only=True))
        records=[{'input_ids':[1,2],'label':0},{'input_ids':[4],'label':1},{'input_ids':[2],'label':0}]
        weights=torch.tensor([.5,3.])
        def fresh():
            torch.manual_seed(42);model=Tiny();optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:lr_factor(step,2,10))
            return model,optimizer,scheduler
        def update(model,optimizer,scheduler):
            optimizer.zero_grad()
            loss=backward_optimizer_batch(model,records,2,0,'cpu',class_weights=weights)
            optimizer.step();scheduler.step()
            return loss
        model,optimizer,scheduler=fresh()
        initial={'parameters_sha256':trainable_parameter_hash(model)}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'initialization.json';check_runtime_policy(path,initial)
            update(model,optimizer,scheduler)
            identity={'loss':'capped_inverse_sqrt'}
            name=save_checkpoint(tmp,model,{'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'rng':torch.get_rng_state()},
                {'global_step':1,'best_checkpoint':None},identity)
            expected_loss=update(model,optimizer,scheduler)
            restored,other_optimizer,other_scheduler=fresh()
            check_runtime_policy(path,{'parameters_sha256':trainable_parameter_hash(restored)})
            _,extra=load_checkpoint(tmp,name,restored,identity)
            other_optimizer.load_state_dict(extra['optimizer']);other_scheduler.load_state_dict(extra['scheduler']);torch.set_rng_state(extra['rng'])
            self.assertEqual(update(restored,other_optimizer,other_scheduler),expected_loss)
            for key,value in model.state_dict().items():torch.testing.assert_close(restored.state_dict()[key],value,rtol=0,atol=0)
            self.assertEqual(other_scheduler.state_dict(),scheduler.state_dict())

    def test_optimizer_schedule_rng_resume_matches_uninterrupted_update(self):
        import torch
        class Tiny:
            def __init__(self):self.layer=torch.nn.Linear(2,1)
            def save_weights(self,p):p.mkdir(parents=True);torch.save(self.layer.state_dict(),p/'head.pt')
            def restore_weights(self,p):self.layer.load_state_dict(torch.load(p/'head.pt',weights_only=True))
        torch.manual_seed(42);a=Tiny()
        opt=torch.optim.AdamW(a.layer.parameters(),lr=.01)
        schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_factor(s,2,10))
        def update(model,optimizer,scheduler):
            optimizer.zero_grad();loss=model.layer(torch.randn(4,2)).square().mean();loss.backward();optimizer.step();scheduler.step()
        update(a,opt,schedule);update(a,opt,schedule)
        with tempfile.TemporaryDirectory() as tmp:
            name=save_checkpoint(tmp,a,{'optimizer':opt.state_dict(),'scheduler':schedule.state_dict(),'rng':torch.get_rng_state()},
                                 {'epoch':0,'next_batch':2,'global_step':2,'samples_seen':8,'best_checkpoint':None},{'id':'same'})
            update(a,opt,schedule)
            expected={n:p.clone() for n,p in a.layer.state_dict().items()}
            b=Tiny();ob=torch.optim.AdamW(b.layer.parameters(),lr=.01)
            sb=torch.optim.lr_scheduler.LambdaLR(ob,lambda s:lr_factor(s,2,10))
            _,extra=load_checkpoint(tmp,name,b,{'id':'same'})
            ob.load_state_dict(extra['optimizer']);sb.load_state_dict(extra['scheduler']);torch.set_rng_state(extra['rng'])
            update(b,ob,sb)
            for n,p in b.layer.state_dict().items():self.assertTrue(torch.equal(p,expected[n]))

    def test_fla_auto8_token_budget_chunking_preserves_order_gradients_and_handles_long_outliers(self):
        from types import SimpleNamespace
        import torch
        from tcm_sd_lab.training.full_support import check_group_gradients, token_budget_chunks

        runtime = resolve_runtime_options(SimpleNamespace(runtime_profile='fla-auto8'), required_profile='fla-auto8')
        self.assertEqual(runtime['kernel'], 'fla')
        self.assertEqual(runtime['train_micro_batch'], 8)
        self.assertEqual(runtime['train_max_padded_tokens'], 3200)
        self.assertEqual(runtime['score_batch_size'], 1)

        records = [
            {'input_ids': [1] * 300, 'label': 0},
            {'input_ids': [2] * 3072, 'label': 1},
            {'input_ids': [3] * 280, 'label': 0},
            {'input_ids': [4] * 290, 'label': 1},
            {'input_ids': [5] * 310, 'label': 0},
            {'input_ids': [6] * 1850, 'label': 1},
            {'input_ids': [7] * 260, 'label': 0},
            {'input_ids': [8] * 270, 'label': 1},
        ]
        chunks = token_budget_chunks(records, max_batch_size=8, max_padded_tokens=3200)
        self.assertEqual(sum(chunks, []), records)
        self.assertEqual([[len(r['input_ids']) for r in c] for c in chunks],
                         [[300], [3072], [280, 290, 310], [1850], [260, 270]])
        for c in chunks:
            if len(c) > 1:
                self.assertLessEqual(len(c) * max(len(r['input_ids']) for r in c), 3200)

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(0.01))
                self.head = torch.nn.Parameter(torch.tensor(0.02))
            def forward(self, input_ids, attention_mask):
                feat = (input_ids * attention_mask).float().sum(dim=1, keepdim=True) / attention_mask.float().sum(dim=1, keepdim=True)
                return torch.cat((self.scale * feat + self.head, -self.scale * feat), dim=1)

        m_ref = Tiny()
        loss_ref = backward_optimizer_batch(m_ref, records, micro_batch_size=1, pad_id=0, device='cpu')
        m_fast = Tiny()
        loss_fast = backward_optimizer_batch(m_fast, records, micro_batch_size=8, pad_id=0, device='cpu', max_padded_tokens=3200)
        self.assertAlmostEqual(loss_ref, loss_fast, places=6)
        torch.testing.assert_close(m_ref.scale.grad, m_fast.scale.grad, rtol=1e-5, atol=1e-6)

        check_group_gradients(([m_fast.scale], [m_fast.head]))
        m_zero = Tiny()
        with self.assertRaises(RuntimeError):
            check_group_gradients(([m_zero.scale], [m_zero.head]))
        m_zero.scale.grad = torch.zeros_like(m_zero.scale)
        m_zero.head.grad = torch.ones_like(m_zero.head)
        with self.assertRaises(RuntimeError):
            check_group_gradients(([m_zero.scale], [m_zero.head]))
        m_zero.scale.grad = torch.tensor(float('nan'))
        with self.assertRaises(RuntimeError):
            check_group_gradients(([m_zero.scale], [m_zero.head]))


if __name__=='__main__':unittest.main()
