import os
from azureml.core import Workspace, Experiment, ScriptRunConfig, Environment
from azureml.core.compute import ComputeTarget, AmlCompute

def main():
    # Credentials from GitHub Secrets [cite: 1017]
    ws = Workspace(
        subscription_id=os.environ['SUBSCRIPTION_ID'],
        resource_group=os.environ['RESOURCE_GROUP'],
        workspace_name=os.environ['WORKSPACE_NAME']
    )

    compute_name = 'cpu-cluster'
    # Setup Cluster [cite: 1035-1042]
    compute_config = AmlCompute.provisioning_configuration(vm_size='STANDARD_DS2_V2', max_nodes=2)
    compute_target = ComputeTarget.create(ws, compute_name, compute_config)
    compute_target.wait_for_completion(show_output=True)

    # Environment from requirements [cite: 1044-1046]
    env = Environment.from_pip_requirements(name='training-env', file_path='requirements.txt')

    src = ScriptRunConfig(source_directory='src', script='train.py', compute_target=compute_target, environment=env)
    run = Experiment(ws, 'github-actions-training').submit(src)
    print(f"Run status: {run.wait_for_completion(show_output=True)}")

if __name__ == '__main__':
    main()