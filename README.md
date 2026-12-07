Experimentation with E-Means Clustering in Terse

The initial v1 engine of tpuf rebuilt the entire index whenever the WAL had grown long enough.
Though simple & reliable, rebuilds are scary creatures. They can easily consume a high order of magnitude of cores in production.
In a sense, the write-amplification is causing compute amplification.

Another problem that shows up in practice is that such rebuilds can happen at any time.
Thus, means of a v2 incremental indexing are needed such as SPFresh.

In an alternate universe, a rendition of durable objects could be used to produce safe rebuilds of the index.
In this fantastical reconciliation of the compute amplification, Terse Durable Actors offers small retryable jobs.

We aim to illustrate such a h4x maneuver in addition to my first implementation of e-means clustering (on CPU infra), where a batch of vectors fits in one small actor and only a few megabytes of state pass between batches.
Though known limitations exist, this fits within the bounds of the actor model. By making each batch a self-contained, retryable unit of work, we permit compute amplification into the system, yet emit an effort to tame failovers & reliability.





References:
[1] https://arxiv.org/abs/2611.09501
