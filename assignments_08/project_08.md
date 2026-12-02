Step 5: Confirmed, My project is set.



Assumes Linux on EC2, PostgreSQL Single-AZ on RDS for 730 hours, and 1,024 GB of S3 Standard storage. The RDS storage, EC2 disk, backups, requests, and data transfer aren’t included, so your calculator total may differ.
Scenario A came to about $1.66 per month for 160 hours of a t3.micro. That low price surprised me. Scenario B was about $2,387.29 per month: $2,233.80 for the p3.2xlarge, $129.94 for the RDS db.m5.large, and about $23.55 for 1,024 GB of S3 Standard. The difference surprised me: the GPU instance alone accounts for most of Scenario B’s cost. A GPU can be worth the price when a workload needs GPU acceleration and finishes much faster, but it would be wasteful to leave one running for ordinary tasks that don’t use it. 

Note: AWS lists t3.micro as 2 vCPUs and 1 GiB of memory, although the assignment describes it as 1 vCPU and 1 GB.




Video like: https://youtu.be/DS3-fSlA6Mg