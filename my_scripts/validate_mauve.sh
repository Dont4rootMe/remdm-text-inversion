export HF_HOME="/mnt/virtual_ai0001071-01239_SR006-nfs2/hf_cache"
export TRANSFORMERS_CACHE="/mnt/virtual_ai0001071-01239_SR006-nfs2/hf_cache/models"
export HF_DATASETS_CACHE="/mnt/virtual_ai0001071-01239_SR006-nfs2/hf_cache/datasets"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WANDB_API_KEY='165399575df39ca6bb057e11a89c4b2220b265b7'
export PYTHONPATH="/mnt/virtual_ai0001071-01239_SR006-nfs2/afedorov/projects/remdm-text-inversion"

global_batch_size=360 # 360
num_sample_batches=1 # 30

mkdir -p results

# ==========================================
#       - check MDLM implementation -
# ==========================================
# python main.py \
#     mode=sample_eval \
#     loader.global_batch_size=$global_batch_size \
#     sampling.sampler="mdlm" \
#     sampling.num_sample_batches=$num_sample_batches \
#     hydra.run.dir="${PWD}/outputs/openwebtext/mdlm" \
# > results/mauve/mdlm_mauve.txt

# ==========================================
#     - check cap ReMDM implementation -
# ==========================================
python main.py \
    mode=sample_eval \
    loader.global_batch_size=$global_batch_size \
    sampling.sampler="remdm-cap" \
    sampling.nucleus_p=0.9 \
    sampling.eta=0.008 \
    sampling.num_sample_batches=$num_sample_batches \
    hydra.run.dir="${PWD}/outputs/openwebtext/remdm-cap" \
> results/mauve/remdm-cap_mauve.txt

# # ==========================================
# #    - check conf ReMDM implementation -
# # ==========================================
# python main.py \
    # mode=sample_eval \
#     loader.global_batch_size=$global_batch_size \
#     sampling.sampler="remdm-conf" \
#     sampling.nucleus_p=0.9 \
#     sampling.num_sample_batches=$num_sample_batches \
#     hydra.run.dir="${PWD}/outputs/openwebtext/remdm-conf" \
# > results/remdm-conf_output.txt

# # # ==========================================
# # #    - check loop ReMDM implementation -
# # # ==========================================
# # python main.py \
# #     mode=sample_eval \
# #     loader.global_batch_size=$global_batch_size \
# #     sampling.sampler="remdm-loop" \
# #     sampling.nucleus_p=0.9 \
# #     sampling.eta=0.008 \
# #     sampling.t_on=0.55 \
# #     sampling.t_off=0.05 \
# #     sampling.alpha_on=0.9 \
# #     sampling.num_sample_batches=$num_sample_batches \
# #     hydra.run.dir="${PWD}/outputs/openwebtext/remdm-loop" \
# # > results/remdm-loop_output.txt

# # ==========================================
# #   - check recale ReMDM implementation -
# # ==========================================
# # python main.py \
# #     mode=sample_eval \
# #     loader.global_batch_size=$global_batch_size \
# #     sampling.sampler="remdm-rescale" \
# #     sampling.nucleus_p=0.9 \
# #     sampling.eta=0.015 \
# #     sampling.num_sample_batches=$num_sample_batches \
# #     hydra.run.dir="${PWD}/outputs/openwebtext/remdm-rescale" \
# # > results/remdm-rescale_output.txt