"""Docker lifecycle with coordinated Flare shutdown."""

from importlib.resources import files
import json
import shlex

from sparkrun.plugins import get_application_profile
from ._compat import DockerExecutor


class FlareDockerExecutor(DockerExecutor):
    executor_name = "flare-docker"

    def _teardown(self, names, *, remove=True):
        source = files("sparkrun_flare").joinpath("_shutdown.py").read_text()
        payload = json.dumps({"names": list(names), "owner": get_application_profile().id, "remove": remove})
        return shlex.join(["python3", "-c", source, payload])

    def generate_exec_serve_script(self, container_name, serve_command, env=None, detached=True, volumes=None, *, sparkrun_labels=None):
        prologue = (
            'printf "%s\\n" "$$" > /tmp/sparkrun_serve.pid\n'
            "read -r _flare_stat < /proc/$$/stat\n"
            "_flare_stat=${_flare_stat##*) }\n"
            'read -r -a _flare_fields <<< "$_flare_stat"\n'
            'printf "%s\\n" "${_flare_fields[19]}" > /tmp/sparkrun_flare.start\n'
        )
        script = super().generate_exec_serve_script(
            container_name, prologue + serve_command, env, detached, volumes, sparkrun_labels=sparkrun_labels
        )
        # The minimal upstream image provides Bash's kill builtin, but no
        # external kill executable. Keep core's launch/watchdog behavior and
        # adapt only its Docker liveness probe to use the available builtin.
        return script.replace(
            f"docker exec {shlex.quote(container_name)} kill -0",
            f"docker exec {shlex.quote(container_name)} bash -c 'kill \"$@\"' flare-process-probe -0",
        )

    def stop_cmd(self, container_name, force=True):
        return self._teardown([container_name], remove=force)

    def teardown_script(self, container_names):
        return self._teardown(container_names) + "\n"

    @staticmethod
    def container_name(cluster_id, role="head"):
        return DockerExecutor.container_name(cluster_id, role) + "_flare"

    @staticmethod
    def node_container_name(cluster_id, rank):
        return DockerExecutor.node_container_name(cluster_id, rank) + "_flare"

    @staticmethod
    def enumerate_containers(cluster_id, num_hosts):
        return [name + "_flare" for name in DockerExecutor.enumerate_containers(cluster_id, num_hosts)]

    def query_status(self, hosts, *, ssh_kwargs=None, host_hardware=None):
        from ._compat import query_flare_status

        return query_flare_status(hosts, ssh_kwargs=ssh_kwargs, host_hardware=host_hardware)
