configfile: "config.yaml"

EVENTS = glob_wildcards(os.path.join(EVENT_DIR, "{event_id}")).event_id

rule all:
    input:
        expand("results/{event_id}_processed.txt", event_id=EVENTS)

rule process_event:
    input:
        "events/{event_id}"
    output:
        "results/{event_id}_processed.txt"
    shell:
        """
        echo Processing {input}
        # Example processing command
        cat {input} | tr 'a-z' 'A-Z' > {output}
        """

rule fullreset:
    shell:
        """
        rm -rf results/{event_id}_processed.txt
        """