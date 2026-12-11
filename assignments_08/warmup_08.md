## Part 1: Cloud Concepts

### Question 1

Cloud computing uses a pay-as-you-go model: you rent computing resources when you need them and pay for what you use. With your own servers, you pay upfront to buy and maintain hardware, even when it is underused.

### Question 2

**Vertical scaling** means giving one machine more power, such as more memory or a faster processor. **Horizontal scaling** means adding more machines to share the work. I might scale vertically to speed up a single, memory-heavy task, and horizontally to serve more users by adding app servers.

- **Viral web app:** Horizontal scaling—add more app instances to handle the increased traffic.
- **Slow model training:** Vertical scaling—use a more powerful machine with a faster GPU and more RAM.
- **Pipeline processing 10,000 files:** Horizontal scaling—split the files across multiple machines.

### Question 3

- **Gmail — SaaS:** You use Google’s finished email application without managing its servers.
- **Azure Virtual Machines — IaaS:** Azure provides virtual computers, while you manage their operating systems and applications.
- **AWS S3 — IaaS (storage):** It provides cloud-based object storage; you manage your files and how your app accesses them.
- **GitHub Codespaces — PaaS:** GitHub provides a hosted coding environment, so you can focus on your code.
- **Snowflake — PaaS:** It provides a managed data platform, so you use its data tools without managing the underlying servers.
- **Supabase — BaaS:** It bundles backend services such as a Postgres database, authentication, storage, and APIs. 

**IaaS** provides basic computing infrastructure, such as virtual machines. The developer manages the operating system, software, and data; Azure Virtual Machines is an example.

**PaaS** provides a managed platform for building or running software. The developer manages the application and its data, while the provider handles much of the underlying infrastructure; GitHub Codespaces is an example.

**SaaS** is a complete application accessed online. The provider manages the application and infrastructure, while the user manages their account and settings; Gmail is an example.

### Question 4

A managed data platform such as Snowflake provides ready-to-use data tools and handles much of the setup and maintenance. Using AWS or GCP directly gives you more control over the individual services, but you take on more configuration and management. A managed platform can save time, while a direct cloud setup may offer more flexibility and choice.

### Question 5

The cloud may not be the best choice for a steady workload if you already have suitable hardware and can run it more cheaply yourself. The best choice depends on the workload and the costs of operating it.

## Part 2: Cloud Landscape

### Question 1

- **AWS:** It offers a broad range of cloud services, making it a common choice for organizations with varied infrastructure needs.
- **Microsoft Azure:** It works well for organizations already using Microsoft tools or needing to connect cloud systems with existing infrastructure.
- **Google Cloud Platform (GCP):** It is known for data and machine-learning services, which can suit organizations with analytics-heavy workloads.

### Question 2

1. Access: Supabase is easier for students to start using because they can create their own accounts quickly, while Azure may require an organization invitation and setup that can delay access.
2. Learning value: Supabase uses a relational database, so students practice working with tables, queries, and structured data—skills that apply to many data jobs. Azure Blob Storage mainly stores files.
3. Pipeline clarity: Supabase lets students keep the pipeline’s raw and enriched data in related tables, making it easier to inspect each stage and find problems.
Reflection: I think Supabase is a good choice for this course because it lets students spend more time learning data concepts and building the pipeline, with less time spent on account setup. The skills learned can also transfer to other databases and cloud platforms.

**Reflection:** I should compare cloud tools based on my project’s needs, cost, ease of setup, and the services I actually plan to use.

### Question 3

1. **Object storage — Amazon S3:** Store the image files in a bucket and retrieve them by filename.
2. **GPU compute — Amazon EC2:** Run a GPU instance for the training job, then shut it down.
3. **Serverless compute — AWS Lambda:** Host API functions that scale with incoming requests.
4. **LLM API — OpenAI API:** Send structured input to a language model and receive a text response.

### Question 4

For a weather-data project, I could collect weather data with a Python script, store it in Supabase, and use AWS Lambda to run the script on a schedule. Using one provider could make setup and account management simpler, but I might give up a service that better fits a particular part of the project.